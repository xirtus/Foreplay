// SPDX-License-Identifier: MPL-2.0
//! Wreckage: what fire and a fall leave of a building's pieces (`foreplay-polyamour::burnt`).
//!
//! Licensed under `MPL-2.0`.
//!
//! [`melted`] takes any closed steel piece and lets it go soft: it sags and twists along its
//! length, its thin parts are eaten through, and its hot end thins out, droops and runs into
//! drops. [`broken`] takes concrete, stone or brick and knocks its corners and edges off, with a
//! rough face where it broke and its reinforcement sticking out.
//!
//! `edge` of the result is `7 + x`: for steel `x` below 0.9 is how near a place is to the melted
//! end, for masonry how far inside the block the surface now lies (0 its old skin, 0.9 its core).

use crate::building_model::Stuff;
use crate::building_pieces::{PieceMesh, PieceVertex};
use crate::building_trim::{join, tube};
use bevy_math::DVec3;
use std::collections::HashMap;

fn hash(p: [i64; 3], seed: u32) -> f64 {
    let mut h = seed ^ 0x9e37_79b9;
    for x in p {
        h = (h ^ x as u32).wrapping_mul(0x85eb_ca6b);
        h ^= h >> 13;
    }
    h = h.wrapping_mul(0xc2b2_ae35);
    f64::from((h ^ (h >> 16)) >> 8) / f64::from(1u32 << 24)
}

/// Smooth noise from 0 to 1.
fn noise(p: DVec3, seed: u32) -> f64 {
    let c = p.floor();
    let f = p - c;
    let f = f * f * (DVec3::splat(3.0) - f * 2.0);
    let c = [c.x as i64, c.y as i64, c.z as i64];
    let mut sum = 0.0;
    for i in 0..8 {
        let o = [i & 1, i >> 1 & 1, i >> 2 & 1];
        let w = (0..3)
            .map(|k| if o[k] == 1 { f[k] } else { 1.0 - f[k] })
            .product::<f64>();
        sum += w * hash(
            [c[0] + o[0] as i64, c[1] + o[1] as i64, c[2] + o[2] as i64],
            seed,
        );
    }
    sum
}

fn rough(p: DVec3, seed: u32) -> f64 {
    0.6 * noise(p, seed) + 0.28 * noise(p * 2.3, seed + 1) + 0.12 * noise(p * 5.1, seed + 2)
}

/// Corners joined by place, so that a closed mesh stays closed when its points move.
struct Skin {
    p: Vec<DVec3>,
    t: Vec<[u32; 3]>,
}

impl Skin {
    fn of(m: &PieceMesh, scale: DVec3) -> Self {
        let mut ids: HashMap<[i64; 3], u32> = HashMap::new();
        let mut p = Vec::new();
        let at: Vec<u32> = m
            .vertices
            .iter()
            .map(|v| {
                let q = DVec3::from(v.pos.map(f64::from));
                *ids.entry((q * 1e5).round().to_array().map(|x| x as i64))
                    .or_insert_with(|| {
                        p.push(q * scale);
                        p.len() as u32 - 1
                    })
            })
            .collect();
        let t = m
            .indices
            .chunks_exact(3)
            .map(|t| [at[t[0] as usize], at[t[1] as usize], at[t[2] as usize]])
            .filter(|t| t[0] != t[1] && t[1] != t[2] && t[0] != t[2])
            .collect();
        Self { p, t }
    }

    /// Splits every edge longer than `long(a, b)` allows, until none is or `most` triangles are
    /// reached. Both sides of an edge split alike, so nothing opens.
    fn split(&mut self, long: &dyn Fn(DVec3, DVec3) -> bool, most: usize) {
        for _ in 0..14 {
            let mut mid: HashMap<(u32, u32), u32> = HashMap::new();
            // only the longest edge of a triangle asks to be split
            for t in &self.t {
                let e = [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])];
                let len = e.map(|(a, b)| self.p[a as usize].distance_squared(self.p[b as usize]));
                let k = if len[0] >= len[1] && len[0] >= len[2] {
                    0
                } else if len[1] >= len[2] {
                    1
                } else {
                    2
                };
                let (a, b) = (e[k].0.min(e[k].1), e[k].0.max(e[k].1));
                if long(self.p[a as usize], self.p[b as usize]) {
                    mid.entry((a, b)).or_insert(u32::MAX);
                }
            }
            if mid.is_empty() || self.t.len() + mid.len() * 2 > most {
                return;
            }
            let mut keys: Vec<_> = mid.keys().copied().collect();
            keys.sort_unstable();
            for k in keys {
                self.p
                    .push((self.p[k.0 as usize] + self.p[k.1 as usize]) * 0.5);
                mid.insert(k, self.p.len() as u32 - 1);
            }
            let old = std::mem::take(&mut self.t);
            for t in old {
                let m = [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])]
                    .map(|(a, b)| mid.get(&(a.min(b), a.max(b))).copied());
                match m {
                    [None, None, None] => self.t.push(t),
                    [Some(a), Some(b), Some(c)] => {
                        self.t
                            .extend([[t[0], a, c], [a, t[1], b], [c, b, t[2]], [a, b, c]])
                    }
                    _ => {
                        // turn it so that the first edge is split and the last is not
                        let r = (0..3)
                            .find(|&r| m[r].is_some() && m[(r + 2) % 3].is_none())
                            .unwrap_or(0);
                        let v = [t[r], t[(r + 1) % 3], t[(r + 2) % 3]];
                        let a = m[r].unwrap_or(v[1]);
                        match m[(r + 1) % 3] {
                            Some(b) => self.t.extend([[v[0], a, v[2]], [a, b, v[2]], [a, v[1], b]]),
                            None => self.t.extend([[v[0], a, v[2]], [a, v[1], v[2]]]),
                        }
                    }
                }
            }
        }
    }

    /// Shaded mesh: smooth where faces meet at less than about 40 degrees.
    fn mesh(&self, edge: &dyn Fn(usize) -> f64) -> PieceMesh {
        let n: Vec<DVec3> = self
            .t
            .iter()
            .map(|t| {
                (self.p[t[1] as usize] - self.p[t[0] as usize])
                    .cross(self.p[t[2] as usize] - self.p[t[0] as usize])
            })
            .collect();
        let mut round: Vec<Vec<u32>> = vec![Vec::new(); self.p.len()];
        for (i, t) in self.t.iter().enumerate() {
            for v in t {
                round[*v as usize].push(i as u32);
            }
        }
        let mut m = PieceMesh::default();
        let mut made: HashMap<(u32, [i32; 3]), u32> = HashMap::new();
        for (i, t) in self.t.iter().enumerate() {
            let own = n[i].normalize_or(DVec3::Y);
            if n[i].length_squared() < 1e-16 {
                continue;
            }
            for &v in t {
                let sum: DVec3 = round[v as usize]
                    .iter()
                    .map(|&k| n[k as usize])
                    .filter(|k| k.normalize_or_zero().dot(own) > 0.76)
                    .sum();
                let s = sum.normalize_or(own);
                let id = *made
                    .entry((v, (s * 200.0).round().as_ivec3().to_array()))
                    .or_insert_with(|| {
                        let p = self.p[v as usize];
                        m.vertices.push(PieceVertex {
                            pos: p.as_vec3().to_array(),
                            normal: s.as_vec3().to_array(),
                            uv: [p.x as f32, p.y as f32],
                            edge: 7.0 + edge(v as usize).clamp(0.0, 0.89) as f32,
                        });
                        m.vertices.len() as u32 - 1
                    });
                m.indices.push(id);
            }
        }
        m
    }

    fn bounds(&self) -> (DVec3, DVec3) {
        self.p
            .iter()
            .fold((DVec3::MAX, DVec3::MIN), |(a, b), p| (a.min(*p), b.max(*p)))
    }
}

/// A steel piece, `scale` times `m`, after the fire. `heat` from 0 (scorched, a little bent) to 1
/// (its end melted away); `fine` is the length of a facet in metres. The sheets are thin and get
/// holes, so draw it from both sides.
#[must_use]
pub fn melted(m: &PieceMesh, scale: DVec3, heat: f64, seed: u32, fine: f64) -> PieceMesh {
    let mut s = Skin::of(m, scale);
    if s.t.is_empty() {
        return PieceMesh::default();
    }
    let (lo, hi) = s.bounds();
    let size = hi - lo;
    let (mid, long) = ((lo + hi) * 0.5, size.max_element());
    let ax = if size.x >= long {
        0
    } else if size.y >= long {
        1
    } else {
        2
    };
    let (b1, b2) = ((ax + 1) % 3, (ax + 2) % 3);
    let wide = size[b1].max(size[b2]).max(0.02);
    let step = fine.max(long / 90.0);
    let most = if fine > 2.0 { 160 } else { 5000 };
    let hot = step * 0.5;
    s.split(
        &|a, b| {
            a.distance(b)
                > if (hi[ax] - a[ax].max(b[ax])) < wide * 2.5 {
                    hot
                } else {
                    step
                }
        },
        most,
    );
    let r = |k: i64| hash([k, 7, 1], seed);
    // the hot end is eaten back unevenly, each strip to its own length
    let melt = ((heat - 0.25) / 0.75).clamp(0.0, 1.0);
    let back = melt * (0.25 + 0.75 * r(1)) * (wide * 2.2).min(long * 0.35);
    let slump = heat * (0.03 + 0.10 * r(2)) * long.min(9.0);
    let side = heat * 0.05 * (r(3) - 0.5) * long.min(9.0);
    let twist = heat * 1.5 * (r(4) - 0.5) * (long / 5.0).min(1.6);
    let (kink, bend) = (0.25 + 0.5 * r(5), heat * 0.7 * (r(6) - 0.35));
    let (sn, cs) = (r(8) * std::f64::consts::TAU).sin_cos();
    let mut near = Vec::with_capacity(s.p.len());
    let mut gone = Vec::with_capacity(s.p.len());
    for p in &mut s.p {
        let q = *p - mid;
        let (u, v, w) = (q[ax], q[b1], q[b2]);
        let end = long * 0.5
            - back * (0.25 + 1.5 * rough(DVec3::new(v, w, 3.7) * (3.2 / wide.max(0.08)), seed));
        let over = (u - end).max(0.0);
        let to_end = ((end - u) / (wide * 1.6 + 0.2)).clamp(0.0, 1.0);
        let x = u.min(end) + over * 0.08;
        let f = (x / long + 0.5).clamp(0.0, 1.0);
        // steel that ran is thinner in the middle of a sheet and rounded at its rim
        let soft = melt * (1.0 - to_end).powi(2);
        let thin = 1.0 - 0.45 * soft;
        let n = |k: u32, z: f64| rough(DVec3::new(x, v, w) * z, seed + k) - 0.5;
        let rag = heat * (0.018 + 0.05 * soft) * (wide / 0.3).min(1.6);
        let (mut a, mut b) = (v * thin + n(10, 5.0) * rag, w * thin + n(20, 5.0) * rag);
        // flanges curl
        let curl = heat * 0.35 * n(30, 1.1);
        (a, b) = (
            a - curl * b * (b / wide).abs(),
            b + curl * a * (a / wide).abs(),
        );
        let (ts, tc) = (twist * f + 0.5 * melt * soft).sin_cos();
        (a, b) = (a * tc - b * ts, a * ts + b * tc);
        let off =
            slump * 4.0 * f * (1.0 - f) + (f - kink).max(0.0) * long * bend + soft * wide * 0.55;
        let mut o = DVec3::ZERO;
        o[ax] = x - bend.abs() * (f - kink).max(0.0) * long * 0.25 + n(40, 5.0) * rag;
        o[b1] = a + off * cs + side * f;
        o[b2] = b + off * sn;
        // holes: thickest near the hot end; both faces of a sheet lie close enough to agree
        let hole = noise(
            DVec3::new(x, v, w) * (1.15 / wide.max(0.12)) + DVec3::splat(9.0),
            seed + 50,
        ) * 0.7
            + 0.3 * noise(DVec3::new(x, v, w) * (3.4 / wide.max(0.12)), seed + 51);
        gone.push(hole + 0.36 * melt * (1.0 - to_end) + 0.06 * melt > 0.80 && over <= 0.0);
        near.push((1.0 - to_end) * (0.35 + 0.65 * melt));
        *p = mid + o;
    }
    s.t.retain(|t| !t.iter().all(|v| gone[*v as usize]));
    let mut out = s.mesh(&|v| near[v]);
    // drops that ran down and set, along the hot end
    if melt > 0.15 && fine < 0.5 {
        let tip: Vec<DVec3> =
            s.p.iter()
                .zip(&near)
                .filter(|(p, n)| **n > 0.3 && p[ax] - mid[ax] > long * 0.5 - back * 1.9 - 0.05)
                .map(|(p, _)| *p)
                .collect();
        for k in 0..(2.0 + 7.0 * melt * (wide / 0.35).min(1.5)) as i64 {
            if tip.is_empty() {
                break;
            }
            let at = tip[((r(100 + k) * tip.len() as f64) as usize).min(tip.len() - 1)];
            let len = (0.05 + 0.24 * r(120 + k) * r(140 + k)) * (0.4 + wide).min(1.0);
            let mut way = DVec3::ZERO;
            way[ax] = 0.7;
            way[b1] = cs + 0.5 * (r(160 + k) - 0.5);
            way[b2] = sn + 0.5 * (r(180 + k) - 0.5);
            let way = way.normalize();
            let w = 0.010 + 0.016 * r(200 + k);
            for (a, b, rad) in [(-0.15, 0.55, w * 1.35), (0.45, 1.0, w * 0.7)] {
                join(
                    &mut out,
                    &hot_tube(at + way * len * a, at + way * len * b, rad),
                );
            }
            // the bead at its tip
            join(
                &mut out,
                &hot_tube(
                    at + way * len * 0.97,
                    at + way * (len * 0.97 + w * 1.5),
                    w * 1.25,
                ),
            );
        }
    }
    out
}

fn hot_tube(a: DVec3, b: DVec3, r: f64) -> PieceMesh {
    let mut t = tube(&[a, b], r, 6);
    for v in &mut t.vertices {
        v.edge = 7.88;
    }
    t
}

/// A block of concrete, stone or brickwork, `scale` times `m`, after the fall: corners sheared
/// off, edges chipped, faces spalled. The second list is its reinforcement, for concrete.
#[must_use]
pub fn broken(
    m: &PieceMesh,
    scale: DVec3,
    harm: f64,
    seed: u32,
    fine: f64,
    bars: bool,
) -> (PieceMesh, PieceMesh) {
    let mut s = Skin::of(m, scale);
    let mut steel = PieceMesh::default();
    if s.t.is_empty() {
        return (PieceMesh::default(), steel);
    }
    let (lo, hi) = s.bounds();
    let (mid, half) = ((lo + hi) * 0.5, (hi - lo) * 0.5);
    let step = fine.max(half.max_element() / 34.0);
    s.split(&|a, b| a.distance(b) > step, 4500);
    let r = |k: i64| hash([k, 3, 5], seed);
    // planes that shear pieces off: across the long way, and at corners
    let ax = (0..3).fold(0, |b, k| if half[k] > half[b] { k } else { b });
    let thin = half.min_element();
    let mut cuts: Vec<(DVec3, f64)> = Vec::new();
    for k in 0..(1.0 + 4.0 * harm) as i64 {
        let mut n = DVec3::new(r(10 + k) - 0.5, r(20 + k) - 0.5, r(30 + k) - 0.5);
        if k == 0 {
            n[ax] = 4.0 * if r(40) < 0.5 { 1.0 } else { -1.0 };
        }
        let n = n.normalize_or(DVec3::X);
        let reach = half.dot(n.abs());
        cuts.push((
            n,
            reach * (1.0 - harm * (if k == 0 { 0.2 } else { 0.10 } + 0.42 * r(50 + k))),
        ));
    }
    let deep: Vec<f64> = s
        .p
        .iter_mut()
        .map(|p| {
            let q0 = *p - mid;
            let mut q = q0;
            for (n, d) in &cuts {
                let ragged = d
                    - (rough(q0 * (0.9 / thin.max(0.1)).min(6.0), seed + 7) - 0.3)
                        * thin.min(0.35)
                        * 0.9
                        * harm;
                let over = q.dot(*n) - ragged;
                if over > 0.0 {
                    q -= *n * over;
                }
            }
            // edges go first: where two faces are near
            let mut gap = (half - q.abs()).to_array();
            gap.sort_by(f64::total_cmp);
            let edge = (1.0 - gap[1] / (0.06 + 0.10 * harm)).clamp(0.0, 1.0);
            let bite = edge * (rough(q0 * 7.0, seed + 11) - 0.25).max(0.0) * (0.05 + 0.13 * harm);
            let spall =
                (rough(q0 * 2.1, seed + 13) - 0.56).max(0.0) * 0.30 * harm * thin.min(0.3) / 0.3;
            let grit = (rough(q0 * 13.0, seed + 17) - 0.5) * 0.02 * harm;
            q -= q.normalize_or_zero() * (bite + spall + grit).min(thin * 0.7);
            *p = mid + q;
            (q.distance(q0) / 0.05).min(1.0)
        })
        .collect();
    let mesh = s.mesh(&|v| deep[v] * 0.89);
    if bars && thin > 0.05 && half[ax] > 0.6 {
        // bars run the long way and end where the block broke, bent any way
        let (n, d) = cuts[0];
        let (b1, b2) = ((ax + 1) % 3, (ax + 2) % 3);
        let (wide, flat) = if half[b1] > half[b2] {
            (b1, b2)
        } else {
            (b2, b1)
        };
        let count = (half[wide] * 2.0 / 0.22).clamp(2.0, 14.0) as i64;
        for k in 0..count {
            let mut a = DVec3::ZERO;
            a[wide] = half[wide] * (2.0 * (k as f64 + 0.5) / count as f64 - 1.0) * 0.9;
            a[flat] = half[flat] * 0.45 * if k % 2 == 0 { 1.0 } else { -1.0 };
            let along = n[ax].signum();
            // where this bar leaves the broken face
            a[ax] = along
                * ((d - n[wide] * a[wide] - n[flat] * a[flat]) / n[ax].abs().max(0.3))
                    .clamp(-half[ax], half[ax]);
            let len = 0.25 + 1.1 * r(70 + k) * harm;
            let mut way = DVec3::ZERO;
            way[ax] = along;
            let mut pts = vec![a - way * 0.3];
            let mut at = a;
            for j in 0..6 {
                let t = f64::from(j) / 5.0;
                let mut w = way;
                w[flat] += (r(90 + k) - 0.5) * 3.0 * t;
                w[wide] += (r(110 + k) - 0.5) * 2.0 * t;
                at += w.normalize() * len / 6.0;
                pts.push(at);
            }
            let pts: Vec<DVec3> = pts.iter().map(|p| mid + *p).collect();
            join(&mut steel, &tube(&pts, 0.011, 5));
        }
        for v in &mut steel.vertices {
            v.edge = 7.2;
        }
    }
    (mesh, steel)
}

/// Whether [`melted`] or [`broken`] suits a stuff.
#[must_use]
pub fn melts(s: Stuff) -> bool {
    matches!(
        s,
        Stuff::Steel
            | Stuff::PaintedSteel
            | Stuff::Stainless
            | Stuff::CastIron
            | Stuff::WroughtIron
            | Stuff::Aluminium
            | Stuff::Bronze
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::building_model::BuildingModel;
    use crate::building_trim::soft_box;
    use crate::skyline_kit::Kit;

    fn open(m: &PieceMesh) -> usize {
        let k = |i: u32| m.vertices[i as usize].pos.map(f32::to_bits);
        let mut n: HashMap<([u32; 3], [u32; 3]), i32> = HashMap::new();
        for t in m.indices.chunks_exact(3) {
            for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                let (a, b) = (k(a), k(b));
                *n.entry((a.min(b), a.max(b))).or_default() += if a < b { 1 } else { -1 };
            }
        }
        n.values().filter(|c| **c != 0).count()
    }

    fn beam() -> PieceMesh {
        let mut m = BuildingModel::default();
        let id = Kit::default().section(&mut m, Stuff::Steel, 0.6, 0.3);
        m.shapes[id as usize].lods[0].mesh.clone()
    }

    fn end(m: &PieceMesh) -> (f32, f32) {
        m.vertices.iter().fold((f32::MAX, f32::MIN), |a, v| {
            (a.0.min(v.pos[0]), a.1.max(v.pos[0]))
        })
    }

    #[test]
    fn a_hot_beam_bends_and_loses_its_end_and_a_cool_one_does_not() {
        let (cool, hot) = (
            melted(&beam(), DVec3::new(7.0, 1.0, 1.0), 0.05, 3, 0.2),
            melted(&beam(), DVec3::new(7.0, 1.0, 1.0), 1.0, 3, 0.2),
        );
        let high = |m: &PieceMesh| {
            m.vertices
                .iter()
                .map(|v| v.pos[1].hypot(v.pos[2]))
                .fold(0.0, f32::max)
        };
        assert!(
            high(&cool) < 0.45 && high(&hot) > 0.6,
            "{} {}",
            high(&cool),
            high(&hot)
        );
        assert!(
            end(&cool).1 > 3.4 && end(&hot).1 < end(&cool).1,
            "{:?} {:?}",
            end(&cool),
            end(&hot)
        );
        assert!(
            hot.vertices
                .iter()
                .all(|v| v.edge >= 7.0 && v.edge < 8.0 && v.pos.iter().all(|x| x.is_finite()))
        );
        // eaten through somewhere
        assert!(open(&hot) > 0);
    }

    #[test]
    fn every_beam_burns_its_own_way() {
        let a = melted(&beam(), DVec3::new(5.0, 1.0, 1.0), 0.8, 1, 0.2);
        assert_eq!(a, melted(&beam(), DVec3::new(5.0, 1.0, 1.0), 0.8, 1, 0.2));
        assert_ne!(a, melted(&beam(), DVec3::new(5.0, 1.0, 1.0), 0.8, 2, 0.2));
    }

    #[test]
    fn a_broken_slab_is_smaller_still_closed_and_shows_its_bars() {
        let block = soft_box(DVec3::splat(-0.5), DVec3::splat(0.5), 0.01);
        for seed in 0..6 {
            let (m, bars) = broken(&block, DVec3::new(6.0, 0.3, 4.0), 0.9, seed, 0.15, true);
            assert_eq!(open(&m), 0, "seed {seed}");
            let (a, b) = end(&m);
            assert!(b - a < 5.95 && b - a > 2.0, "{}", b - a);
            assert!(!bars.indices.is_empty());
            assert!(
                m.vertices.iter().any(|v| v.edge > 7.5) && m.vertices.iter().any(|v| v.edge < 7.3)
            );
        }
    }
}
