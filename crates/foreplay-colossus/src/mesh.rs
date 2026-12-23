// SPDX-License-Identifier: MPL-2.0
//! From flesh to a skinned mesh.

use crate::flesh::{Hide, Lump, body};
use bevy_math::{Affine3A, IVec3, Mat3A, Vec3, Vec3A};
use rayon::prelude::*;
use std::collections::HashMap;

/// A closed surface that follows up to four joints a point.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Skinned {
    pub hide: Hide,
    pub rest: Vec<Vec3>,
    pub normal: Vec<Vec3>,
    pub joints: Vec<[u16; 4]>,
    pub weights: Vec<[f32; 4]>,
    /// How open each point lies to the sky and the air round it, 0 in a deep fold to 1.
    pub open: Vec<f32>,
    pub indices: Vec<u32>,
}

/// One part of a body with its own cover: its flesh and the fineness it is cut at.
#[allow(missing_debug_implementations)]
pub struct Part<'a> {
    pub hide: Hide,
    pub lumps: Vec<Lump>,
    /// Side of a cell, metres.
    pub cell: f32,
    /// Pushes the surface out or in: point, its distance so far.
    pub relief: Option<Relief<'a>>,
}

pub type Relief<'a> = Box<dyn Fn(Vec3) -> f32 + Sync + 'a>;

const N: i32 = 8;

struct Block {
    corner: IVec3,
    lumps: Vec<Lump>,
    d: Vec<f32>,
}

/// A point of the hide: its cell, place, normal, joints, their weights, openness.
type Found = (IVec3, Vec3, Vec3, [u16; 4], [f32; 4], f32);

impl Skinned {
    /// Cuts the surface of `part`. Blocks of cells far from the surface are never looked at.
    #[must_use]
    pub fn grow(part: &Part) -> Self {
        let h = part.cell;
        let reach = part.lumps.iter().map(|l| l.melt).fold(0.0, f32::max);
        let (mut lo, mut hi) = (Vec3::MAX, Vec3::MIN);
        for l in part.lumps.iter().filter(|l| !l.hollow) {
            let (c, r) = l.bound();
            lo = lo.min(c - r - reach);
            hi = hi.max(c + r + reach);
        }
        if lo.x > hi.x {
            return Self { hide: part.hide, ..Self::default() };
        }
        let wide = h * N as f32;
        let (b0, b1) = ((lo / wide).floor().as_ivec3(), (hi / wide).ceil().as_ivec3());
        let relief = |p: Vec3| part.relief.as_ref().map_or(0.0, |r| r(p));
        let corners: Vec<IVec3> = (b0.z..b1.z).flat_map(|z| (b0.y..b1.y).flat_map(move |y| (b0.x..b1.x).map(move |x| IVec3::new(x, y, z)))).collect();
        let blocks: Vec<Block> = corners
            .into_par_iter()
            .filter_map(|b| {
                let mid = (b.as_vec3() + 0.5) * wide;
                let round = wide * 0.87 + h;
                let lumps: Vec<Lump> = part.lumps.iter().filter(|l| {
                    let (c, r) = l.bound();
                    (c - mid).length() < r + round + l.melt + 2.0
                }).copied().collect();
                if lumps.iter().all(|l| l.hollow) || body(lumps.iter(), mid).abs() > round * 1.8 + 2.0 {
                    return None;
                }
                let m = N + 1;
                let d: Vec<f32> = (0..m * m * m)
                    .map(|k| {
                        let p = (b * N + IVec3::new(k % m, k / m % m, k / m / m)).as_vec3() * h;
                        let d = body(lumps.iter(), p);
                        if d.abs() < 3.0 { d - relief(p) * stout(&lumps, p) } else { d }
                    })
                    .collect();
                let first = d[0] < 0.0;
                d.iter().any(|x| (*x < 0.0) != first).then_some(Block { corner: b * N, lumps, d })
            })
            .collect();
        // one point in every cell that the surface crosses
        let points: Vec<Vec<Found>> = blocks
            .par_iter()
            .map(|b| {
                let mut out = Vec::new();
                for c in 0..N * N * N {
                    let c = IVec3::new(c % N, c / N % N, c / N / N);
                    let v: [f32; 8] = std::array::from_fn(|k| b.at(c + corner(k)));
                    let (mut p, mut n) = (Vec3::ZERO, 0.0);
                    for a in 0..8 {
                        for axis in 0..3 {
                            let e = a | (1 << axis);
                            if e != a && (v[a] < 0.0) != (v[e] < 0.0) {
                                let t = v[a] / (v[a] - v[e]);
                                p += corner(a).as_vec3().lerp(corner(e).as_vec3(), t);
                                n += 1.0;
                            }
                        }
                    }
                    if n == 0.0 {
                        continue;
                    }
                    let at = ((b.corner + c).as_vec3() + p / n) * h;
                    let e = h * 0.5;
                    let f = |q: Vec3| body(b.lumps.iter(), q) - relief(q) * stout(&b.lumps, at);
                    let g = Vec3::new(f(at + Vec3::X * e) - f(at - Vec3::X * e), f(at + Vec3::Y * e) - f(at - Vec3::Y * e), f(at + Vec3::Z * e) - f(at - Vec3::Z * e));
                    let (j, w) = hold(&b.lumps, at);
                    let n = g.normalize_or(Vec3::Y);
                    let open = [0.5f32, 1.2, 2.6].iter().map(|s| (body(b.lumps.iter(), at + n * *s) / s).clamp(0.0, 1.0)).sum::<f32>() / 3.0;
                    out.push((b.corner + c, at, n, j, w, open));
                }
                out
            })
            .collect();
        let mut out = Self { hide: part.hide, ..Self::default() };
        let mut names: HashMap<IVec3, u32> = HashMap::with_capacity(points.iter().map(Vec::len).sum());
        for (c, p, n, j, w, open) in points.into_iter().flatten() {
            names.insert(c, out.rest.len() as u32);
            out.rest.push(p);
            out.normal.push(n);
            out.joints.push(j);
            out.weights.push(w);
            out.open.push(open);
        }
        // a face for every crossed edge, between the four cells round it
        out.indices = blocks
            .par_iter()
            .flat_map_iter(|b| {
                let names = &names;
                (0..N * N * N).flat_map(move |c| {
                    let c = IVec3::new(c % N, c / N % N, c / N / N);
                    (0..3).filter_map(move |axis| {
                        let step = IVec3::from_array(std::array::from_fn(|k| i32::from(k == axis)));
                        let (u, v) = (IVec3::from_array(std::array::from_fn(|k| i32::from(k == (axis + 1) % 3))), IVec3::from_array(std::array::from_fn(|k| i32::from(k == (axis + 2) % 3))));
                        let (s, e) = (b.at(c) < 0.0, b.at(c + step) < 0.0);
                        if s == e {
                            return None;
                        }
                        let g = b.corner + c;
                        let q = [g - u - v, g - v, g, g - u].map(|x| names.get(&x).copied());
                        let [Some(a), Some(b), Some(c), Some(d)] = q else { return None };
                        Some(if s { [a, b, c, a, c, d] } else { [a, c, b, a, d, c] })
                    })
                })
            })
            .flatten_iter()
            .collect();
        out
    }

    /// The surface moved by the skeleton: points and normals.
    #[must_use]
    pub fn posed(&self, moves: &[Affine3A]) -> (Vec<Vec3>, Vec<Vec3>) {
        self.rest
            .par_iter()
            .zip(&self.normal)
            .zip(self.joints.par_iter().zip(&self.weights))
            .map(|((p, n), (j, w))| {
                let mut m = Mat3A::ZERO;
                let mut t = Vec3A::ZERO;
                for k in 0..4 {
                    let q = &moves[j[k] as usize];
                    m += q.matrix3 * w[k];
                    t += q.translation * w[k];
                }
                (Vec3::from(m * Vec3A::from(*p) + t), Vec3::from(m * Vec3A::from(*n)).normalize_or(Vec3::Y))
            })
            .unzip()
    }
}

fn corner(k: usize) -> IVec3 {
    IVec3::new((k & 1) as i32, (k >> 1 & 1) as i32, (k >> 2 & 1) as i32)
}

impl Block {
    fn at(&self, c: IVec3) -> f32 {
        let m = N + 1;
        self.d[(c.x + c.y * m + c.z * m * m) as usize]
    }
}

/// How much relief the flesh at `p` can bear, 0 to 1: fins and barbels stay smooth and whole.
fn stout(lumps: &[Lump], p: Vec3) -> f32 {
    let (mut sum, mut all) = (0.0, 1e-6);
    for l in lumps.iter().filter(|l| !l.hollow) {
        let w = (-(l.distance(p).max(-1.0)) * 2.0).exp();
        let r = (l.ra.min(l.rb) + 0.5 * l.belly) * l.flat.map_or(1.0, |f| f.length().min(1.0));
        sum += w * ((r - 0.35) / 2.4).clamp(0.0, 1.0);
        all += w;
    }
    sum / all
}

/// The joints that hold a point of the surface, nearest flesh strongest.
fn hold(lumps: &[Lump], p: Vec3) -> ([u16; 4], [f32; 4]) {
    let mut by: Vec<(usize, f32)> = Vec::new();
    for l in lumps.iter().filter(|l| !l.hollow) {
        let size = (l.ra.max(l.rb) + l.belly).max(0.2);
        // how deep the point is in this lump, in parts of the lump's own thickness
        let w = (-(l.distance(p).max(-size) / (0.22 * size + 0.4))).exp();
        match by.iter_mut().find(|b| b.0 == l.joint) {
            Some(b) => b.1 = b.1.max(w),
            None => by.push((l.joint, w)),
        }
    }
    by.sort_by(|a, b| b.1.total_cmp(&a.1));
    by.truncate(4);
    let sum: f32 = by.iter().map(|b| b.1).sum::<f32>().max(1e-20);
    let (mut j, mut w) = ([0u16; 4], [0.0; 4]);
    for (k, b) in by.iter().enumerate() {
        j[k] = b.0 as u16;
        w[k] = b.1 / sum;
    }
    if by.is_empty() {
        w[0] = 1.0;
    }
    (j, w)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_ball_is_closed_and_faces_out() {
        let part = Part { hide: Hide::Skin, lumps: vec![Lump::ball(0, Vec3::new(3.0, 1.0, -2.0), 5.0)], cell: 0.4, relief: None };
        let m = Skinned::grow(&part);
        let mut edges: HashMap<(u32, u32), i32> = HashMap::new();
        let mut volume = 0.0;
        for t in m.indices.chunks_exact(3) {
            for k in 0..3 {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                *edges.entry((a.min(b), a.max(b))).or_default() += if a < b { 1 } else { -1 };
            }
            let [a, b, c] = [0, 1, 2].map(|k| m.rest[t[k] as usize]);
            volume += a.dot(b.cross(c)) / 6.0;
        }
        assert!(edges.values().all(|n| *n == 0), "every edge is used once each way");
        let want = 4.0 / 3.0 * std::f32::consts::PI * 125.0;
        assert!((volume - want).abs() < want * 0.01, "{volume} against {want}");
        assert!(m.weights.iter().all(|w| (w.iter().sum::<f32>() - 1.0).abs() < 1e-4));
    }
}
