// SPDX-License-Identifier: MPL-2.0
//! From flesh to a skinned mesh.

use crate::flesh::{FastLump, Hide, Lump, body_bounds_on_ball, body_fast};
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
const M: usize = (N + 1) as usize;
const BLOCK_SAMPLES: usize = M * M * M;

struct Block {
    corner: IVec3,
    solids: Vec<FastLump>,
    hollows: Vec<FastLump>,
    d: Box<[f32; BLOCK_SAMPLES]>,
}

/// A point of the hide: its cell, place, normal, joints, their weights, openness.
type Found = (IVec3, Vec3, Vec3, [u16; 4], [f32; 4], f32);

impl Skinned {
    /// Cuts the surface of `part`. Blocks of cells far from the surface are never looked at.
    #[must_use]
    pub fn grow(part: &Part) -> Self {
        let bounds = if part.relief.is_some() { (f32::NEG_INFINITY, f32::INFINITY) } else { (0.0, 0.0) };
        Self::grow_bounded(part, bounds.0, bounds.1, None)
    }

    /// Cuts the surface of `part` when `part.relief` (if any) is guaranteed to lie in `[relief_lo, relief_hi]`,
    /// with an optional cheap conservative `can_flip(p, base_d)` predicate that returns `false` when
    /// `base_d - relief(p) * stout(p)` is guaranteed to keep the sign of `base_d`.
    #[must_use]
    pub(crate) fn grow_bounded(
        part: &Part,
        relief_lo: f32,
        relief_hi: f32,
        can_flip: Option<&(dyn Fn(Vec3, f32) -> bool + Sync)>,
    ) -> Self {
        let h = part.cell;
        if !h.is_finite() || h <= 0.0 {
            return Self { hide: part.hide, ..Self::default() };
        }
        let wide = h * N as f32;
        if !wide.is_finite() || wide <= 0.0 {
            return Self { hide: part.hide, ..Self::default() };
        }
        let reach = part
            .lumps
            .iter()
            .map(|l| l.melt)
            .filter(|m| m.is_finite())
            .fold(0.0f32, f32::max)
            .max(0.0);
        let round = wide * 0.87 + h;
        let has_relief = part.relief.is_some();
        let relief_fn = part.relief.as_deref();
        let bounded_relief = has_relief && relief_lo.is_finite() && relief_hi.is_finite();
        let r_lo = relief_lo.min(0.0);
        let r_hi = relief_hi.max(0.0);
        let (mut lo, mut hi) = (Vec3::MAX, Vec3::MIN);
        let mut all_solids: Vec<(FastLump, f32)> = Vec::new();
        let mut all_hollows: Vec<(FastLump, f32)> = Vec::new();
        for l in &part.lumps {
            if !l.is_finite() {
                continue;
            }
            let fast = FastLump::from_lump(l);
            if !fast.center.is_finite() || !fast.bound_r.is_finite() {
                continue;
            }
            let r_limit = fast.bound_r + round + fast.melt.max(0.0) + 2.0;
            let r_limit_sq = r_limit * r_limit;
            if l.hollow {
                all_hollows.push((fast, r_limit_sq));
            } else {
                lo = lo.min(fast.center - fast.bound_r - reach);
                hi = hi.max(fast.center + fast.bound_r + reach);
                all_solids.push((fast, r_limit_sq));
            }
        }
        if all_solids.is_empty() || !lo.is_finite() || !hi.is_finite() || lo.x > hi.x || lo.y > hi.y || lo.z > hi.z {
            return Self { hide: part.hide, ..Self::default() };
        }
        let b0_f = (lo / wide).floor();
        let b1_f = (hi / wide).ceil();
        // Exact powers of two in f32 leaving >1e9 headroom for b * N +/- N and g - u - v.
        const MIN_BLOCK: i32 = -(1 << 27);
        const MAX_BLOCK: i32 = 1 << 27;
        if !b0_f.is_finite()
            || !b1_f.is_finite()
            || b0_f.min_element() < MIN_BLOCK as f32
            || b1_f.max_element() > MAX_BLOCK as f32
        {
            return Self { hide: part.hide, ..Self::default() };
        }
        let (b0, b1) = (b0_f.as_ivec3(), b1_f.as_ivec3());
        if b0.min_element() < MIN_BLOCK || b1.max_element() > MAX_BLOCK {
            return Self { hide: part.hide, ..Self::default() };
        }
        let (nx, ny, nz) = (
            (b1.x - b0.x).max(0) as usize,
            (b1.y - b0.y).max(0) as usize,
            (b1.z - b0.z).max(0) as usize,
        );
        if nx.checked_mul(ny).and_then(|v| v.checked_mul(nz)).is_none_or(|n| n == 0) {
            return Self { hide: part.hide, ..Self::default() };
        }
        let corners: Vec<IVec3> = (b0.z..b1.z).flat_map(|z| (b0.y..b1.y).flat_map(move |y| (b0.x..b1.x).map(move |x| IVec3::new(x, y, z)))).collect();
        // Exact circumradius of a block (side 8h), 4h sub-cube, and 2h leaf octant (+ small fp epsilon).
        let half_diag_block = wide * 0.866_025_4 + h * 1e-3;
        let half_diag_sub = (h * 4.0) * 0.866_025_4 + h * 1e-3;
        let half_diag_oct = (h * 2.0) * 0.866_025_4 + h * 1e-3;
        // For unbounded custom relief, relief is only applied when |base_d| < 3.0, so any ball
        // strictly outside [-3.0, 3.0] cannot flip sign.
        let cull_lo = if !has_relief { 0.0 } else if bounded_relief { r_lo } else { -3.0 };
        let cull_hi = if !has_relief { 0.0 } else if bounded_relief { r_hi } else { 3.0 };
        let blocks: Vec<Block> = corners
            .into_par_iter()
            .map_init(
                || (Vec::<FastLump>::new(), Vec::<FastLump>::new()),
                |(solids, hollows), b| {
                    let base_i = IVec3::new(b.x.checked_mul(N)?, b.y.checked_mul(N)?, b.z.checked_mul(N)?);
                    let mid = (b.as_vec3() + 0.5) * wide;
                    solids.clear();
                    for (l, limit_sq) in &all_solids {
                        if (l.center - mid).length_squared() < *limit_sq {
                            solids.push(*l);
                        }
                    }
                    if solids.is_empty() {
                        return None;
                    }
                    hollows.clear();
                    for (l, limit_sq) in &all_hollows {
                        if (l.center - mid).length_squared() < *limit_sq {
                            hollows.push(*l);
                        }
                    }
                    // Exact monotonic interval cull on the entire block before sampling any grid point.
                    let (b_lo, b_hi) = body_bounds_on_ball(solids, hollows, mid, half_diag_block);
                    if b_lo > cull_hi || b_hi < cull_lo {
                        return None;
                    }
                    let xs: [f32; M] = std::array::from_fn(|x| (base_i.x + x as i32) as f32 * h);
                    let ys: [f32; M] = std::array::from_fn(|y| (base_i.y + y as i32) as f32 * h);
                    let zs: [f32; M] = std::array::from_fn(|z| (base_i.z + z as i32) as f32 * h);
                    let all_stout_zero = has_relief && solids.iter().all(|l| l.stout_factor == 0.0);
                    let use_relief = relief_fn.filter(|_| !all_stout_zero);
                    let sub_lo_bound = if use_relief.is_none() { 0.0 } else { cull_lo };
                    let sub_hi_bound = if use_relief.is_none() { 0.0 } else { cull_hi };

                    let mut d = [0.0f32; BLOCK_SAMPLES];
                    let mut computed = [false; BLOCK_SAMPLES];
                    // Level 0: interval-cull each of the 8 sub-cubes (4h side).
                    let mut active_leaf = [false; 64];
                    let mut any_leaf = false;
                    for sz in 0..2 {
                        let oz0 = sz * 4;
                        let smz = (base_i.z + (oz0 + 2) as i32) as f32 * h;
                        for sy in 0..2 {
                            let oy0 = sy * 4;
                            let smy = (base_i.y + (oy0 + 2) as i32) as f32 * h;
                            for sx in 0..2 {
                                let ox0 = sx * 4;
                                let smx = (base_i.x + (ox0 + 2) as i32) as f32 * h;
                                let (s_lo, s_hi) = body_bounds_on_ball(solids, hollows, Vec3::new(smx, smy, smz), half_diag_sub);
                                if s_lo > sub_hi_bound || s_hi < sub_lo_bound {
                                    let fill = if s_lo > sub_hi_bound { 10.0 } else { -10.0 };
                                    for z in oz0..=oz0 + 4 {
                                        for y in oy0..=oy0 + 4 {
                                            for x in ox0..=ox0 + 4 {
                                                let idx = x + y * M + z * M * M;
                                                if !computed[idx] {
                                                    d[idx] = fill;
                                                }
                                            }
                                        }
                                    }
                                    continue;
                                }
                                // Level 1: interval-cull each of the 8 leaf octants (2h side) in this sub-cube.
                                for lz in 0..2 {
                                    let bz = oz0 + lz * 2;
                                    let omz = (base_i.z + (bz + 1) as i32) as f32 * h;
                                    for ly in 0..2 {
                                        let by = oy0 + ly * 2;
                                        let omy = (base_i.y + (by + 1) as i32) as f32 * h;
                                        for lx in 0..2 {
                                            let bx = ox0 + lx * 2;
                                            let omx = (base_i.x + (bx + 1) as i32) as f32 * h;
                                            let (o_lo, o_hi) = body_bounds_on_ball(solids, hollows, Vec3::new(omx, omy, omz), half_diag_oct);
                                            if o_lo > sub_hi_bound || o_hi < sub_lo_bound {
                                                let fill = if o_lo > sub_hi_bound { 10.0 } else { -10.0 };
                                                for z in bz..=bz + 2 {
                                                    for y in by..=by + 2 {
                                                        for x in bx..=bx + 2 {
                                                            let idx = x + y * M + z * M * M;
                                                            if !computed[idx] {
                                                                d[idx] = fill;
                                                            }
                                                        }
                                                    }
                                                }
                                            } else {
                                                active_leaf[(sx * 2 + lx) + (sy * 2 + ly) * 4 + (sz * 2 + lz) * 16] = true;
                                                any_leaf = true;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if !any_leaf {
                        return None;
                    }
                    // Level 2: evaluate base SDF on all vertices of active 2h leaf octants.
                    let mut min_base = f32::MAX;
                    let mut max_base = f32::MIN;
                    for lz in 0..4 {
                        for ly in 0..4 {
                            for lx in 0..4 {
                                if !active_leaf[lx + ly * 4 + lz * 16] {
                                    continue;
                                }
                                let (bx, by, bz) = (lx * 2, ly * 2, lz * 2);
                                for (z, &pz) in zs.iter().enumerate().skip(bz).take(3) {
                                    for (y, &py) in ys.iter().enumerate().skip(by).take(3) {
                                        for (x, &px) in xs.iter().enumerate().skip(bx).take(3) {
                                            let idx = x + y * M + z * M * M;
                                            let val = if computed[idx] {
                                                d[idx]
                                            } else {
                                                let v = body_fast(solids, hollows, Vec3::new(px, py, pz));
                                                d[idx] = v;
                                                computed[idx] = true;
                                                v
                                            };
                                            min_base = min_base.min(val);
                                            max_base = max_base.max(val);
                                        }
                                    }
                                }
                            }
                        }
                    }

                    if let Some(rf) = use_relief {
                        if min_base > sub_hi_bound || max_base < sub_lo_bound {
                            return None;
                        }
                        if bounded_relief {
                            let mut evaluated = [false; BLOCK_SAMPLES];
                            let mut neg = [false; BLOCK_SAMPLES];
                            let mut any_diff = false;
                            let mut first_neg = false;
                            for idx in 0..BLOCK_SAMPLES {
                                let bd = d[idx];
                                let val = if computed[idx] && bd >= r_lo && bd <= r_hi && bd.abs() < 3.0 {
                                    let x = idx % M;
                                    let y = (idx / M) % M;
                                    let z = idx / (M * M);
                                    let p = Vec3::new(xs[x], ys[y], zs[z]);
                                    if can_flip.is_none_or(|pred| pred(p, bd)) {
                                        evaluated[idx] = true;
                                        let s = stout_fast(solids, p, bd);
                                        if s != 0.0 { bd - rf(p) * s } else { bd }
                                    } else {
                                        bd
                                    }
                                } else {
                                    bd
                                };
                                d[idx] = val;
                                let is_neg = val < 0.0;
                                neg[idx] = is_neg;
                                if idx == 0 {
                                    first_neg = is_neg;
                                } else if is_neg != first_neg {
                                    any_diff = true;
                                }
                            }
                            if !any_diff {
                                return None;
                            }
                            for (z, &pz) in zs.iter().enumerate() {
                                for (y, &py) in ys.iter().enumerate() {
                                    for (x, &px) in xs.iter().enumerate() {
                                        let idx = x + y * M + z * M * M;
                                        if evaluated[idx] || !computed[idx] || d[idx].abs() >= 3.0 {
                                            continue;
                                        }
                                        let s = neg[idx];
                                        let touches_flip = (x > 0 && neg[idx - 1] != s)
                                            || (x + 1 < M && neg[idx + 1] != s)
                                            || (y > 0 && neg[idx - M] != s)
                                            || (y + 1 < M && neg[idx + M] != s)
                                            || (z > 0 && neg[idx - M * M] != s)
                                            || (z + 1 < M && neg[idx + M * M] != s);
                                        if touches_flip {
                                            let p = Vec3::new(px, py, pz);
                                            let bd = d[idx];
                                            let st = stout_fast(solids, p, bd);
                                            if st != 0.0 {
                                                d[idx] -= rf(p) * st;
                                            }
                                        }
                                    }
                                }
                            }
                            return Some(Block {
                                corner: base_i,
                                solids: solids.clone(),
                                hollows: hollows.clone(),
                                d: Box::new(d),
                            });
                        }
                        // Unbounded custom relief: evaluate relief at every computed vertex with |base_d| < 3.0.
                        let mut any_diff = false;
                        let mut first_neg = false;
                        for idx in 0..BLOCK_SAMPLES {
                            let bd = d[idx];
                            let val = if computed[idx] && bd.abs() < 3.0 {
                                let x = idx % M;
                                let y = (idx / M) % M;
                                let z = idx / (M * M);
                                let p = Vec3::new(xs[x], ys[y], zs[z]);
                                let s = stout_fast(solids, p, bd);
                                if s != 0.0 { bd - rf(p) * s } else { bd }
                            } else {
                                bd
                            };
                            d[idx] = val;
                            let is_neg = val < 0.0;
                            if idx == 0 {
                                first_neg = is_neg;
                            } else if is_neg != first_neg {
                                any_diff = true;
                            }
                        }
                        return any_diff.then(|| Block {
                            corner: base_i,
                            solids: solids.clone(),
                            hollows: hollows.clone(),
                            d: Box::new(d),
                        });
                    }
                    let first_neg = d[0] < 0.0;
                    let any_diff = d.iter().any(|x| (*x < 0.0) != first_neg);
                    any_diff.then(|| Block {
                        corner: base_i,
                        solids: solids.clone(),
                        hollows: hollows.clone(),
                        d: Box::new(d),
                    })
                },
            )
            .flatten()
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
                                let t = (v[a] / (v[a] - v[e])).clamp(0.0, 1.0);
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
                    let (j, w, stout_at) = hold_and_stout(&b.solids, at, has_relief);
                    let g = if let Some(rf) = relief_fn.filter(|_| stout_at != 0.0) {
                        let f = |q: Vec3| body_fast(&b.solids, &b.hollows, q) - rf(q) * stout_at;
                        Vec3::new(f(at + Vec3::X * e) - f(at - Vec3::X * e), f(at + Vec3::Y * e) - f(at - Vec3::Y * e), f(at + Vec3::Z * e) - f(at - Vec3::Z * e))
                    } else {
                        let f = |q: Vec3| body_fast(&b.solids, &b.hollows, q);
                        Vec3::new(f(at + Vec3::X * e) - f(at - Vec3::X * e), f(at + Vec3::Y * e) - f(at - Vec3::Y * e), f(at + Vec3::Z * e) - f(at - Vec3::Z * e))
                    };
                    let n = g.normalize_or(Vec3::Y);
                    let open = [0.5f32, 1.2, 2.6]
                        .iter()
                        .map(|s| (body_fast(&b.solids, &b.hollows, at + n * *s) / s).clamp(0.0, 1.0))
                        .sum::<f32>()
                        / 3.0;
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
        const AXES: [(IVec3, IVec3, IVec3); 3] = [
            (IVec3::X, IVec3::Y, IVec3::Z),
            (IVec3::Y, IVec3::Z, IVec3::X),
            (IVec3::Z, IVec3::X, IVec3::Y),
        ];
        out.indices = blocks
            .par_iter()
            .flat_map_iter(|b| {
                let names = &names;
                (0..N * N * N).flat_map(move |c| {
                    let c = IVec3::new(c % N, c / N % N, c / N / N);
                    AXES.into_iter().filter_map(move |(step, u, v)| {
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
                    if w[k] == 0.0 {
                        continue;
                    }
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
    #[inline]
    fn at(&self, c: IVec3) -> f32 {
        let m = N + 1;
        self.d[(c.x + c.y * m + c.z * m * m) as usize]
    }
}

/// How much relief the flesh at `p` can bear, 0 to 1: fins and barbels stay smooth and whole.
#[inline]
fn stout_fast(solids: &[FastLump], p: Vec3, base_d: f32) -> f32 {
    let skip_margin = base_d + 10.0;
    let (mut sum, mut all) = (0.0f32, 1e-6f32);
    for l in solids {
        if l.can_skip(p, skip_margin) {
            continue;
        }
        let w = (-(l.distance(p).max(-1.0)) * 2.0).exp();
        sum += w * l.stout_factor;
        all += w;
    }
    sum / all
}

#[inline]
fn bubble_up(top: &mut [Option<(u16, f32)>; 4], mut k: usize, w: f32) {
    while k > 0 {
        if let Some(prev) = top[k - 1]
            && w.total_cmp(&prev.1).is_gt()
        {
            top.swap(k, k - 1);
            k -= 1;
            continue;
        }
        break;
    }
}

/// Aggregates each joint's max weight in first-appearance order (inline up to 16 distinct joints,
/// spilling only on >16) and selects the top 4 matching `sort_by(|a, b| b.1.total_cmp(&a.1))`.
fn select_top4_joints(entries: impl IntoIterator<Item = (u16, f32)>) -> [Option<(u16, f32)>; 4] {
    let mut inline = [(0u16, 0.0f32); 16];
    let mut inline_len = 0usize;
    let mut overflow: Vec<(u16, f32)> = Vec::new();

    for (joint, w) in entries {
        if let Some(slot) = inline[..inline_len].iter_mut().find(|s| s.0 == joint) {
            slot.1 = slot.1.max(w);
        } else if let Some(slot) = overflow.iter_mut().find(|s| s.0 == joint) {
            slot.1 = slot.1.max(w);
        } else if inline_len < inline.len() {
            inline[inline_len] = (joint, w);
            inline_len += 1;
        } else {
            overflow.push((joint, w));
        }
    }

    let mut top: [Option<(u16, f32)>; 4] = [None; 4];
    for &(joint, w) in inline[..inline_len].iter().chain(overflow.iter()) {
        let mut inserted = false;
        for i in 0..4 {
            if top[i].is_none() {
                top[i] = Some((joint, w));
                bubble_up(&mut top, i, w);
                inserted = true;
                break;
            }
        }
        if !inserted
            && let Some((_, min_w)) = top[3]
            && w.total_cmp(&min_w).is_gt()
        {
            top[3] = Some((joint, w));
            bubble_up(&mut top, 3, w);
        }
    }
    top
}

/// The joints that hold a point of the surface, nearest flesh strongest, and optional stoutness.
#[inline]
fn hold_and_stout(solids: &[FastLump], p: Vec3, need_stout: bool) -> ([u16; 4], [f32; 4], f32) {
    let mut stout_sum = 0.0f32;
    let mut stout_all = 1e-6f32;
    let top = select_top4_joints(solids.iter().map(|l| {
        let dist = l.distance(p);
        if need_stout {
            let sw = (-(dist.max(-1.0)) * 2.0).exp();
            stout_sum += sw * l.stout_factor;
            stout_all += sw;
        }
        // how deep the point is in this lump, in parts of the lump's own thickness
        let w = (-(dist.max(-l.hold_size) / l.hold_denom)).exp();
        (l.joint, w)
    }));
    let mut sum = 0.0f32;
    let mut count = 0usize;
    for slot in top.iter().flatten() {
        sum += slot.1;
        count += 1;
    }
    let denom = sum.max(1e-20);
    let (mut j, mut w) = ([0u16; 4], [0.0; 4]);
    for (k, slot) in top.iter().flatten().enumerate() {
        j[k] = slot.0;
        w[k] = slot.1 / denom;
    }
    if count == 0 {
        w[0] = 1.0;
    }
    let s = if need_stout { stout_sum / stout_all } else { 0.0 };
    (j, w, s)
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

    #[test]
    fn grow_guards_non_positive_and_non_finite_cell() {
        for cell in [0.0, -1.0, -0.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let part = Part {
                hide: Hide::Horn,
                lumps: vec![Lump::ball(0, Vec3::ZERO, 2.0)],
                cell,
                relief: None,
            };
            let m = Skinned::grow(&part);
            assert_eq!(m.hide, Hide::Horn);
            assert!(m.rest.is_empty(), "cell={cell} should return empty mesh");
            assert!(m.normal.is_empty());
            assert!(m.indices.is_empty());
        }
    }

    #[test]
    fn grow_ignores_non_finite_lumps_cleanly() {
        let part = Part {
            hide: Hide::Skin,
            lumps: vec![
                Lump::ball(0, Vec3::splat(f32::NAN), 2.0),
                Lump::ball(0, Vec3::ZERO, f32::INFINITY),
                // P1 #4: NaN fields that f32::max() previously swallowed
                Lump::new(0, Vec3::ZERO, Vec3::X, 1.0, f32::NAN),
                Lump::new(0, Vec3::ZERO, Vec3::X, 1.0, 1.0).belly(f32::NAN),
                Lump::new(0, Vec3::ZERO, Vec3::X, 1.0, 1.0).flat(Vec3::new(f32::NAN, 1.0, 0.0)),
                Lump::new(0, Vec3::ZERO, Vec3::X, 1.0, 1.0).melt(f32::NAN),
            ],
            cell: 0.5,
            relief: None,
        };
        let m = Skinned::grow(&part);
        assert!(m.rest.is_empty());
        assert!(m.indices.is_empty());
    }

    #[test]
    fn grow_guards_extreme_coordinates_against_grid_overflow() {
        // P1 #3: b * N and base_i +/- 8 would overflow i32 without power-of-two f32-exact bounds.
        let wide = 0.5 * N as f32;
        let edge_pos = (1u32 << 28) as f32 * wide - 4.0;
        let edge_neg = -((1u32 << 28) as f32) * wide + 4.0;
        for center in [Vec3::splat(1.2e9), Vec3::splat(edge_pos), Vec3::splat(edge_neg)] {
            let part = Part {
                hide: Hide::Skin,
                lumps: vec![Lump::ball(0, center, 8.0)],
                cell: 0.5,
                relief: None,
            };
            let m = Skinned::grow(&part);
            assert!(m.rest.is_empty(), "center={center:?} should be guarded");
            assert!(m.indices.is_empty());
        }
    }

    #[test]
    fn grow_exact_dense_parity_on_non_lipschitz_counterexamples() {
        use crate::flesh::body;
        // Dense reference implementation with zero hierarchical or mid-point culling.
        fn dense_grow(part: &Part) -> Skinned {
            let h = part.cell;
            let reach = part.lumps.iter().map(|l| l.melt).fold(0.0f32, f32::max);
            let (mut lo, mut hi) = (Vec3::MAX, Vec3::MIN);
            for l in part.lumps.iter().filter(|l| !l.hollow) {
                let (c, r) = l.bound();
                lo = lo.min(c - r - reach);
                hi = hi.max(c + r + reach);
            }
            let wide = h * N as f32;
            let (b0, b1) = ((lo / wide).floor().as_ivec3(), (hi / wide).ceil().as_ivec3());
            let mut blocks = Vec::new();
            for bz in b0.z..b1.z {
                for by in b0.y..b1.y {
                    for bx in b0.x..b1.x {
                        let b = IVec3::new(bx, by, bz);
                        let mid = (b.as_vec3() + 0.5) * wide;
                        let round = wide * 0.87 + h;
                        let lumps: Vec<Lump> = part
                            .lumps
                            .iter()
                            .filter(|l| {
                                let (c, r) = l.bound();
                                (c - mid).length() < r + round + l.melt + 2.0
                            })
                            .copied()
                            .collect();
                        if lumps.iter().all(|l| l.hollow) {
                            continue;
                        }
                        let m = N + 1;
                        let d: Vec<f32> = (0..m * m * m)
                            .map(|k| {
                                let p = (b * N + IVec3::new(k % m, k / m % m, k / m / m)).as_vec3() * h;
                                body(lumps.iter(), p)
                            })
                            .collect();
                        let first = d[0] < 0.0;
                        if d.iter().any(|x| (*x < 0.0) != first) {
                            blocks.push((b * N, lumps, d));
                        }
                    }
                }
            }
            let at_fn = |d: &[f32], c: IVec3| d[(c.x + c.y * (N + 1) + c.z * (N + 1) * (N + 1)) as usize];
            let mut out = Skinned { hide: part.hide, ..Skinned::default() };
            let mut names: HashMap<IVec3, u32> = HashMap::new();
            for (bc, bl, d) in &blocks {
                for c in 0..N * N * N {
                    let c = IVec3::new(c % N, c / N % N, c / N / N);
                    let v: [f32; 8] = std::array::from_fn(|k| at_fn(d, c + corner(k)));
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
                    let at = ((*bc + c).as_vec3() + p / n) * h;
                    let e = h * 0.5;
                    let f = |q: Vec3| body(bl.iter(), q);
                    let g = Vec3::new(f(at + Vec3::X * e) - f(at - Vec3::X * e), f(at + Vec3::Y * e) - f(at - Vec3::Y * e), f(at + Vec3::Z * e) - f(at - Vec3::Z * e));
                    let n = g.normalize_or(Vec3::Y);
                    names.insert(*bc + c, out.rest.len() as u32);
                    out.rest.push(at);
                    out.normal.push(n);
                }
            }
            for (bc, _, d) in &blocks {
                for c in 0..N * N * N {
                    let c = IVec3::new(c % N, c / N % N, c / N / N);
                    for axis in 0..3 {
                        let step = IVec3::from_array(std::array::from_fn(|k| i32::from(k == axis)));
                        let (u, v) = (
                            IVec3::from_array(std::array::from_fn(|k| i32::from(k == (axis + 1) % 3))),
                            IVec3::from_array(std::array::from_fn(|k| i32::from(k == (axis + 2) % 3))),
                        );
                        let (s, e) = (at_fn(d, c) < 0.0, at_fn(d, c + step) < 0.0);
                        if s == e {
                            continue;
                        }
                        let g = *bc + c;
                        let q = [g - u - v, g - v, g, g - u].map(|x| names.get(&x).copied());
                        let [Some(a), Some(b), Some(c), Some(d)] = q else { continue };
                        out.indices.extend(if s { [a, b, c, a, c, d] } else { [a, c, b, a, d, c] });
                    }
                }
            }
            out
        }

        // All five P0 non-Lipschitz counterexamples caught by audit:
        let cases: [(&str, Lump, f32); 5] = [
            ("belly_2", Lump::new(0, Vec3::new(0.0, -0.75, 0.5), Vec3::new(1.0, -0.75, 0.5), 0.5, 0.5).belly(2.0), 0.5),
            ("belly_neg_5_9", Lump::new(0, Vec3::ZERO, Vec3::new(2.0, 0.0, 0.0), 6.0, 6.0).belly(-5.9), 0.5),
            ("belly_6", Lump::new(0, Vec3::ZERO, Vec3::new(1.5, 0.0, 0.0), 0.5, 0.5).belly(6.0), 0.5),
            ("steep_taper", Lump::new(0, Vec3::ZERO, Vec3::new(0.5, 0.0, 0.0), 0.1, 8.0), 0.5),
            ("flat_thin_5", Lump::new(0, Vec3::ZERO, Vec3::new(2.0, 0.0, 0.0), 1.5, 1.5).flat(Vec3::Y * 5.0), 0.5),
        ];
        for (name, lump, cell) in cases {
            let part = Part { hide: Hide::Skin, lumps: vec![lump], cell, relief: None };
            let got = Skinned::grow(&part);
            let want = dense_grow(&part);
            assert!(!want.rest.is_empty(), "{name}: dense reference should be non-empty");
            assert_eq!(got.rest.len(), want.rest.len(), "{name}: vert count mismatch ({} vs {})", got.rest.len(), want.rest.len());
            assert_eq!(got.indices, want.indices, "{name}: index mismatch");
            let max_v = got.rest.iter().zip(&want.rest).map(|(a, b)| (*a - *b).abs().max_element()).fold(0.0f32, f32::max);
            let max_n = got.normal.iter().zip(&want.normal).map(|(a, b)| (*a - *b).abs().max_element()).fold(0.0f32, f32::max);
            assert!(max_v < 1e-5, "{name}: max_v={max_v}");
            assert!(max_n < 1e-5, "{name}: max_n={max_n}");
        }
    }

    #[test]
    fn hold_stack_top4_matches_reference_sort() {
        let lumps = vec![
            Lump::ball(0, Vec3::new(0.0, 0.0, 0.0), 1.5),
            Lump::ball(1, Vec3::new(1.0, 0.0, 0.0), 1.2),
            Lump::ball(2, Vec3::new(-1.2, 0.5, 0.0), 1.0),
            Lump::ball(3, Vec3::new(0.0, 1.5, 0.0), 1.1),
            Lump::ball(4, Vec3::new(0.0, 0.0, 2.0), 0.9),
            Lump::ball(5, Vec3::new(0.0, -3.0, 0.0), 1.0),
            // Duplicate joint 5 much closer later: tests eviction + re-insertion max semantics
            Lump::ball(5, Vec3::new(0.1, 0.0, 0.0), 1.4),
            Lump::ball(6, Vec3::new(0.2, 0.2, 0.2), 1.3),
        ];
        let fast: Vec<FastLump> = lumps.iter().map(FastLump::from_lump).collect();
        let p = Vec3::new(0.3, 0.1, 0.2);

        let mut by: Vec<(usize, f32)> = Vec::new();
        for l in &lumps {
            let size = (l.ra.max(l.rb) + l.belly).max(0.2);
            let w = (-(l.distance(p).max(-size) / (0.22 * size + 0.4))).exp();
            match by.iter_mut().find(|b| b.0 == l.joint) {
                Some(b) => b.1 = b.1.max(w),
                None => by.push((l.joint, w)),
            }
        }
        by.sort_by(|a, b| b.1.total_cmp(&a.1));
        by.truncate(4);
        let sum: f32 = by.iter().map(|b| b.1).sum::<f32>().max(1e-20);
        let (mut ref_j, mut ref_w) = ([0u16; 4], [0.0; 4]);
        for (k, b) in by.iter().enumerate() {
            ref_j[k] = b.0 as u16;
            ref_w[k] = b.1 / sum;
        }

        let (j, w, _) = hold_and_stout(&fast, p, true);
        assert_eq!(j, ref_j);
        for k in 0..4 {
            assert!((w[k] - ref_w[k]).abs() < 1e-6, "weight {k}: {} vs {}", w[k], ref_w[k]);
        }
    }

    #[test]
    fn hold_top4_preserves_first_appearance_tie_break_after_eviction_and_overflow() {
        let tied = [(0, 0.1), (1, 1.0), (2, 1.0), (3, 1.0), (4, 1.0), (0, 1.0)];
        let got = select_top4_joints(tied);
        assert_eq!(
            got,
            [Some((0, 1.0)), Some((1, 1.0)), Some((2, 1.0)), Some((3, 1.0))]
        );

        // Overflow (>16 distinct joints) with eviction and tied reinsertion of joint 0.
        let mut many: Vec<(u16, f32)> = vec![(0, 0.1), (1, 1.0), (2, 1.0), (3, 1.0)];
        for j in 4..20u16 {
            many.push((j, if j == 4 { 1.0 } else { 0.5 }));
        }
        many.push((0, 1.0));
        let mut ref_by: Vec<(u16, f32)> = Vec::new();
        for &(j, w) in &many {
            match ref_by.iter_mut().find(|b| b.0 == j) {
                Some(b) => b.1 = b.1.max(w),
                None => ref_by.push((j, w)),
            }
        }
        ref_by.sort_by(|a, b| b.1.total_cmp(&a.1));
        ref_by.truncate(4);
        assert_eq!(
            select_top4_joints(many),
            [Some(ref_by[0]), Some(ref_by[1]), Some(ref_by[2]), Some(ref_by[3])]
        );
    }

    #[test]
    fn grow_bounded_matches_unbounded_with_hollows_flat_belly_relief() {
        let lumps = vec![
            Lump::new(0, Vec3::new(-3.0, 0.0, 0.0), Vec3::new(3.0, 0.0, 0.0), 2.0, 1.4).belly(0.6).melt(1.2),
            Lump::new(1, Vec3::new(0.0, -1.5, 0.0), Vec3::new(0.0, 2.5, 0.0), 1.5, 1.0).flat(Vec3::Z * 0.45).melt(0.8),
            Lump::ball(0, Vec3::new(1.5, 0.4, 0.8), 0.9).melt(0.4).cut(),
        ];
        let mk_relief = || -> Option<Relief<'static>> {
            Some(Box::new(|p: Vec3| (p.x * 1.3).sin() * 0.25 + (p.y * 1.7).cos() * 0.15))
        };
        let p_unbounded = Part { hide: Hide::Skin, lumps: lumps.clone(), cell: 0.35, relief: mk_relief() };
        let p_bounded = Part { hide: Hide::Skin, lumps, cell: 0.35, relief: mk_relief() };
        let a = Skinned::grow(&p_unbounded);
        let b = Skinned::grow_bounded(&p_bounded, -0.41, 0.41, None);
        assert_eq!(a.rest.len(), b.rest.len());
        assert_eq!(a.indices, b.indices);
        let max_v = a.rest.iter().zip(&b.rest).map(|(x, y)| (*x - *y).length()).fold(0.0f32, f32::max);
        let max_n = a.normal.iter().zip(&b.normal).map(|(x, y)| (*x - *y).length()).fold(0.0f32, f32::max);
        assert!(max_v < 1e-5, "max_v={max_v}");
        assert!(max_n < 1e-5, "max_n={max_n}");
    }
}
