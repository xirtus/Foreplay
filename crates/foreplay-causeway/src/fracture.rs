// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Cracks in a thin layer that sticks to what lies under it: asphalt that shrinks in the cold,
//! asphalt whose base gives way under wheels, mud that dries.
//!
//! The layer is a net of springs between nodes on an uneven triangular grid. Every node is also
//! tied to the ground by a spring. As the layer shrinks, stress builds over the length
//! `reach` = sqrt(layer stiffness / ground stiffness); the most overloaded spring breaks, its
//! load moves to its neighbours, and so a crack runs. Cracks space themselves by `reach`, meet
//! at right angles, and close off pieces, with no pattern drawn by hand.
use foreplay_lattice::util::Rng;

/// What the layer is like at one place.
#[derive(Clone, Copy, Debug)]
pub struct Layer {
    /// How much it wants to shrink, across and along (strain).
    pub shrink: [f32; 2],
    /// Strain at which it tears.
    pub strength: f32,
}

/// The net to break.
#[derive(Clone, Copy, Debug)]
pub struct Net {
    /// Low corner (m).
    pub from: [f32; 2],
    /// Size (m).
    pub size: [f32; 2],
    /// Distance between nodes (m).
    pub pitch: f32,
    /// How far stress reaches through the layer before the ground takes it up (m).
    pub reach: f32,
    pub seed: u32,
    /// The shrinking is applied in this many steps.
    pub steps: u32,
    /// Cracks shorter than this many springs are left out.
    pub shortest: u32,
}

/// One straight bit of a crack.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Crack {
    pub a: [f32; 2],
    pub b: [f32; 2],
    /// Opening at each end (m).
    pub open: [f32; 2],
    /// Which crack it belongs to.
    pub line: u32,
}

/// A broken layer.
#[derive(Clone, Debug, Default)]
pub struct Broken {
    pub cracks: Vec<Crack>,
    nx: usize,
    nz: usize,
    from: [f32; 2],
    pitch: f32,
    node: Vec<[f32; 2]>,
    /// The piece each node belongs to.
    piece: Vec<u32>,
    /// Middle (x, z) and area (m2) of each piece.
    pub pieces: Vec<[f32; 3]>,
}

const ROW: f32 = 0.866_025_4;
/// Sideways stiffness of a spring over its stiffness along its length. Without it a row held by
/// slanted springs slides aside instead of tearing, and no crack runs.
const SIDEWAYS: f32 = 0.4;
const SQRT_ONE_MINUS_SIDEWAYS: f32 = 0.774_596_7;
/// Successive over-relaxation factor for Gauss-Seidel equilibrium sweeps.
const SOR_OMEGA: f32 = 1.45;
/// Minimum valid spring length (m) to prevent divide-by-zero / degenerate normals.
const MIN_SPRING_LEN: f32 = 1e-12;
/// Minimum valid 2x2 stiffness determinant before clamping node inverse to zero.
const MIN_DET: f32 = 1e-12;
/// Relative displacement tolerance per node (scaled by `min_hold * pitch`) below which
/// quiescent regions sleep until woken by a broken spring or a new load step.
const FRONTIER_TOL_SCALE: f32 = 1e-5;
/// Minimum active live nodes in a round to amortize worker barrier synchronization.
const PAR_SWEEP_THRESHOLD: usize = 8_000;
/// Minimum incident live springs in a round to run parallel spring evaluation.
const PAR_CHECK_THRESHOLD: usize = 16_000;

fn find(up: &mut [u32], mut a: u32) -> u32 {
    while up[a as usize] != a {
        up[a as usize] = up[up[a as usize] as usize];
        a = up[a as usize];
    }
    a
}
fn join(up: &mut [u32], a: u32, b: u32) {
    let (a, b) = (find(up, a), find(up, b));
    // the lower number leads, so the result does not depend on the order
    up[a.max(b) as usize] = a.min(b);
}

#[inline]
fn node_color(i: usize, j: usize) -> usize {
    (i + 2 * (j & 1)) % 3
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SolverNode {
    nbr: [u32; 6],
    /// Unit direction scaled by `sqrt(1 - SIDEWAYS)`, or `[0.0, 0.0]` for empty slots.
    p: [[f32; 2]; 6],
    /// `SOR_OMEGA * K^-1 = [m00, m01, m11]`.
    m: [f32; 3],
    /// Own-shrink force vector (multiplied by load fraction `f`).
    rhs: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SpringHot {
    a: u32,
    b: u32,
    s: u32,
    dlx: f32,
    dlz: f32,
    own0: f32,
    own1: f32,
    hold_sq: f32,
    inv_hold: f32,
}

struct SolveState {
    nodes: Vec<SolverNode>,
    live_springs: Vec<SpringHot>,
    row_spring_range: Vec<(usize, usize)>,
    whole: Vec<bool>,
}

#[inline]
fn pack_uv(x: f32, z: f32) -> u64 {
    u64::from(x.to_bits()) | (u64::from(z.to_bits()) << 32)
}

#[inline]
fn unpack_uv(bits: u64) -> (f32, f32) {
    (f32::from_bits(bits as u32), f32::from_bits((bits >> 32) as u32))
}

#[inline]
fn update_color_range_du(
    nodes: &[SolverNode],
    u: &[std::sync::atomic::AtomicU64],
    lo: usize,
    hi: usize,
    f: f32,
) -> f32 {
    use std::sync::atomic::Ordering::Relaxed;
    let mut du_max = 0.0f32;
    for kl in lo..hi {
        let nd = &nodes[kl];
        let mut sum_ux = 0.0f32;
        let mut sum_uz = 0.0f32;
        let mut sx = 0.0f32;
        let mut sz = 0.0f32;
        for j in 0..6 {
            let (unx, unz) = unpack_uv(u[nd.nbr[j] as usize].load(Relaxed));
            let px = nd.p[j][0];
            let pz = nd.p[j][1];
            sum_ux += unx;
            sum_uz += unz;
            let dot = px * unx + pz * unz;
            sx += dot * px;
            sz += dot * pz;
        }
        let fx = SIDEWAYS * sum_ux + sx + f * nd.rhs[0];
        let fz = SIDEWAYS * sum_uz + sz + f * nd.rhs[1];
        let (ukx, ukz) = unpack_uv(u[kl].load(Relaxed));
        let nx = -0.45 * ukx + nd.m[0] * fx + nd.m[1] * fz;
        let nz = -0.45 * ukz + nd.m[1] * fx + nd.m[2] * fz;
        u[kl].store(pack_uv(nx, nz), Relaxed);
        let dux = nx - ukx;
        let duz = nz - ukz;
        let du_sq = dux * dux + duz * duz;
        if du_sq > du_max {
            du_max = du_sq;
        }
    }
    du_max
}

#[inline]
fn check_springs_slice(
    springs: &[SpringHot],
    u: &[std::sync::atomic::AtomicU64],
    f: f32,
    out: &mut Vec<(f32, usize)>,
) {
    use std::sync::atomic::Ordering::Relaxed;
    for sp in springs {
        let (ax, az) = unpack_uv(u[sp.a as usize].load(Relaxed));
        let (bx, bz) = unpack_uv(u[sp.b as usize].load(Relaxed));
        let dux = bx - ax;
        let duz = bz - az;
        let e0 = sp.dlx * dux + sp.dlz * duz + sp.own0 * f;
        let e1 = sp.dlx * duz - sp.dlz * dux + sp.own1 * f;
        let t = e0.max(0.0);
        let num = t * t + SIDEWAYS * e1 * e1;
        if num > sp.hold_sq {
            let l = num.sqrt() * sp.inv_hold;
            if l.is_finite() && l > 1.0 {
                out.push((l, sp.s as usize));
            }
        }
    }
}

#[inline]
fn check_springs_sparse(
    springs: &[SpringHot],
    u: &[std::sync::atomic::AtomicU64],
    f: f32,
    load: &mut [f32],
    in_over: &mut [u8],
    over_list: &mut Vec<usize>,
) {
    use std::sync::atomic::Ordering::Relaxed;
    for sp in springs {
        let s = sp.s as usize;
        let (ax, az) = unpack_uv(u[sp.a as usize].load(Relaxed));
        let (bx, bz) = unpack_uv(u[sp.b as usize].load(Relaxed));
        let dux = bx - ax;
        let duz = bz - az;
        let e0 = sp.dlx * dux + sp.dlz * duz + sp.own0 * f;
        let e1 = sp.dlx * duz - sp.dlz * dux + sp.own1 * f;
        let t = e0.max(0.0);
        let num = t * t + SIDEWAYS * e1 * e1;
        if num > sp.hold_sq {
            let l = num.sqrt() * sp.inv_hold;
            if l.is_finite() && l > 1.0 {
                load[s] = l;
                if in_over[s] == 0 {
                    in_over[s] = 1;
                    over_list.push(s);
                }
            } else if in_over[s] != 0 {
                load[s] = 0.0;
            }
        } else if in_over[s] != 0 {
            load[s] = 0.0;
        }
    }
}

impl Net {
    /// Break the layer that `layer(x, z)` describes.
    #[must_use]
    pub fn fracture(&self, layer: impl Fn(f32, f32) -> Layer) -> Broken {
        use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, Ordering::Relaxed};
        use std::sync::{Barrier, Mutex, RwLock};

        let p = self.pitch;
        if !p.is_finite()
            || p <= 0.0
            || !self.reach.is_finite()
            || self.reach <= 0.0
            || !self.from[0].is_finite()
            || !self.from[1].is_finite()
            || !self.size[0].is_finite()
            || !self.size[1].is_finite()
            || self.size[0] <= 0.0
            || self.size[1] <= 0.0
        {
            return Broken::default();
        }
        let row_p = p * ROW;
        let nxf = self.size[0] / p;
        let nzf = self.size[1] / row_p;
        if !nxf.is_finite() || !nzf.is_finite() || nxf < 0.0 || nzf < 0.0 {
            return Broken::default();
        }
        let nx = nxf as usize + 2;
        let nz = nzf as usize + 2;
        let Some(n) = nx.checked_mul(nz) else {
            return Broken::default();
        };
        let Some(ns) = n.checked_mul(3) else {
            return Broken::default();
        };
        if ns > 0x7fff_ffff {
            return Broken::default();
        }

        let mut rng = Rng(self.seed.wrapping_mul(2_654_435_761) | 1);
        let mut node = Vec::with_capacity(n);
        let mut at = Vec::with_capacity(n);
        for j in 0..nz {
            let z = self.from[1] + j as f32 * row_p;
            let shift = 0.5 * (j & 1) as f32;
            for i in 0..nx {
                let x = self.from[0] + (i as f32 + shift) * p;
                let q = [x + (rng.f() - 0.5) * 0.62 * p, z + (rng.f() - 0.5) * 0.62 * p];
                node.push(q);
                let raw = layer(q[0], q[1]);
                if raw.shrink[0].is_finite()
                    && raw.shrink[1].is_finite()
                    && raw.strength.is_finite()
                    && raw.strength > 0.0
                {
                    at.push(raw);
                } else {
                    at.push(Layer { shrink: [0.0, 0.0], strength: 0.0 });
                }
            }
        }
        // three springs belong to each node: right, down-left, down-right
        let to_ij = |i: usize, j: usize, k: usize, d: usize| -> Option<usize> {
            if d == 0 {
                return (i + 1 < nx).then_some(k + 1);
            }
            if j + 1 >= nz {
                return None;
            }
            let i2 = i as isize + (j & 1) as isize - (d == 1) as isize;
            (i2 >= 0 && (i2 as usize) < nx).then(|| (j + 1) * nx + i2 as usize)
        };

        let (mut dir, mut own_len, mut other) = (
            vec![[0.0f32; 2]; ns],
            vec![[0.0f32; 2]; ns],
            vec![u32::MAX; ns],
        );
        let mut own = vec![[0.0f32; 2]; ns];
        let mut inv_len = vec![1.0f32; ns];
        let mut hold = vec![1.0f32; ns];
        let mut into = vec![[u32::MAX; 3]; n];
        for j in 0..nz {
            let row = j * nx;
            for i in 0..nx {
                let k = row + i;
                for d in [0usize, 1, 2] {
                    let Some(o) = to_ij(i, j, k, d) else { continue };
                    let (a, b) = (at[k], at[o]);
                    if a.strength <= 0.0 || b.strength <= 0.0 {
                        continue;
                    }
                    let ex = node[o][0] - node[k][0];
                    let ez = node[o][1] - node[k][1];
                    let l = (ex * ex + ez * ez).sqrt();
                    if !l.is_finite() || l <= MIN_SPRING_LEN {
                        continue;
                    }
                    let inv_l = 1.0 / l;
                    let dd = [ex * inv_l, ez * inv_l];
                    // along the spring and across it
                    let pull0 = 0.5 * (a.shrink[0] + b.shrink[0]) * dd[0];
                    let pull1 = 0.5 * (a.shrink[1] + b.shrink[1]) * dd[1];
                    let o0 = pull0 * dd[0] + pull1 * dd[1];
                    let o1 = pull1 * dd[0] - pull0 * dd[1];
                    let h = 0.5 * (a.strength + b.strength) * (0.88 + 0.24 * rng.f());
                    if !o0.is_finite() || !o1.is_finite() || !h.is_finite() || h <= 0.0 {
                        continue;
                    }
                    let hold_sq = h * h;
                    if !hold_sq.is_finite() || hold_sq <= 0.0 {
                        continue;
                    }
                    let ol0 = o0 * l;
                    let ol1 = o1 * l;
                    let cfx = ol0 * dd[0] - SIDEWAYS * ol1 * dd[1];
                    let cfz = ol0 * dd[1] + SIDEWAYS * ol1 * dd[0];
                    let kxx = dd[0] * dd[0] + SIDEWAYS * dd[1] * dd[1];
                    let kxz = (1.0 - SIDEWAYS) * dd[0] * dd[1];
                    if !cfx.is_finite() || !cfz.is_finite() || !kxx.is_finite() || !kxz.is_finite() {
                        continue;
                    }
                    let s = 3 * k + d;
                    dir[s] = dd;
                    inv_len[s] = inv_l;
                    own[s] = [o0, o1];
                    own_len[s] = [ol0, ol1];
                    hold[s] = h;
                    other[s] = o as u32;
                    into[o][d] = s as u32;
                }
            }
        }

        // where nothing shrinks, nothing moves; group live nodes by 3-coloring and track per-row ranges
        let mut buckets: [Vec<usize>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut row_c_counts = vec![[0usize; 3]; nz];
        let mut row_live_counts = vec![0usize; nz];
        for j in 0..nz {
            let row = j * nx;
            for i in 0..nx {
                let k = row + i;
                let a = at[k];
                if a.strength > 0.0 && a.shrink[0].max(a.shrink[1]) > 0.02 * a.strength {
                    let c = node_color(i, j);
                    buckets[c].push(k);
                    row_c_counts[j][c] += 1;
                    row_live_counts[j] += 1;
                }
            }
        }
        let c_start = [0, buckets[0].len(), buckets[0].len() + buckets[1].len()];
        let c_end = [c_start[1], c_start[2], c_start[2] + buckets[2].len()];
        let live_len = c_end[2];
        let mut row_c_range = vec![[(0usize, 0usize); 3]; nz];
        for c in 0..3 {
            let mut pos = c_start[c];
            for j in 0..nz {
                let cnt = row_c_counts[j][c];
                row_c_range[j][c] = (pos, pos + cnt);
                pos += cnt;
            }
        }
        let mut live = Vec::with_capacity(live_len);
        for b in buckets {
            live.extend(b);
        }
        let sentinel = live_len as u32;
        let mut to_live = vec![sentinel; n];
        for (kl, &k) in live.iter().enumerate() {
            to_live[k] = kl as u32;
        }
        let ground_raw = (p / self.reach).powi(2) * 1.5;
        let ground = if ground_raw.is_finite() && ground_raw >= 0.0 { ground_raw } else { 0.0 };
        let u: Vec<AtomicU64> = (0..=live_len).map(|_| AtomicU64::new(0)).collect();
        let whole: Vec<bool> = other.iter().map(|&o| o != u32::MAX).collect();

        let rebuild_node = |kl: usize, whole: &[bool], nodes: &mut [SolverNode]| {
            let k = live[kl];
            let (mut kxx, mut kxz, mut kzz) = (ground, 0.0f32, ground);
            let (mut rx, mut rz) = (0.0f32, 0.0f32);
            let mut slot = 0usize;
            let mut nbr = [sentinel; 6];
            let mut pv = [[0.0f32; 2]; 6];
                for (d, &in_s) in into[k].iter().enumerate() {
                    let s = 3 * k + d;
                    if whole[s] {
                        let [d0, d1] = dir[s];
                        kxx += d0 * d0 + SIDEWAYS * d1 * d1;
                        kxz += (1.0 - SIDEWAYS) * d0 * d1;
                        kzz += d1 * d1 + SIDEWAYS * d0 * d0;
                        let [ol0, ol1] = own_len[s];
                        rx += ol0 * d0 - SIDEWAYS * ol1 * d1;
                        rz += ol0 * d1 + SIDEWAYS * ol1 * d0;
                        let nb = to_live[other[s] as usize];
                        if nb != sentinel {
                            nbr[slot] = nb;
                            pv[slot] = [d0 * SQRT_ONE_MINUS_SIDEWAYS, d1 * SQRT_ONE_MINUS_SIDEWAYS];
                            slot += 1;
                        }
                    }
                    if in_s != u32::MAX && whole[in_s as usize] {
                        let s = in_s as usize;
                        let [d0, d1] = dir[s];
                        kxx += d0 * d0 + SIDEWAYS * d1 * d1;
                        kxz += (1.0 - SIDEWAYS) * d0 * d1;
                        kzz += d1 * d1 + SIDEWAYS * d0 * d0;
                        let [ol0, ol1] = own_len[s];
                        rx -= ol0 * d0 - SIDEWAYS * ol1 * d1;
                        rz -= ol0 * d1 + SIDEWAYS * ol1 * d0;
                        let nb = to_live[s / 3];
                        if nb != sentinel {
                            nbr[slot] = nb;
                            pv[slot] = [d0 * SQRT_ONE_MINUS_SIDEWAYS, d1 * SQRT_ONE_MINUS_SIDEWAYS];
                            slot += 1;
                        }
                    }
                }
            let det = kxx * kzz - kxz * kxz;
            let m = if det.is_finite() && det > MIN_DET {
                let inv_det = SOR_OMEGA / det;
                [kzz * inv_det, -kxz * inv_det, kxx * inv_det]
            } else {
                [0.0, 0.0, 0.0]
            };
            nodes[kl] = SolverNode { nbr, p: pv, m, rhs: [rx, rz] };
        };

        let mut nodes = vec![
            SolverNode { nbr: [sentinel; 6], p: [[0.0; 2]; 6], m: [0.0; 3], rhs: [0.0; 2] };
            live_len
        ];
        for kl in 0..live_len {
            rebuild_node(kl, &whole, &mut nodes);
        }

        // Build `live_springs` in ascending original `s` order (row by row) so per-row slices are contiguous.
        let mut live_springs: Vec<SpringHot> = Vec::with_capacity(live_len * 3);
        let mut row_spring_range = vec![(0usize, 0usize); nz];
        let mut min_hold = f32::INFINITY;
        for (j, row_range) in row_spring_range.iter_mut().enumerate() {
            let s_start = live_springs.len();
            let row = j * nx;
            for i in 0..nx {
                let k = row + i;
                let a = to_live[k];
                if a == sentinel {
                    continue;
                }
                for d in 0..3 {
                    let s = 3 * k + d;
                    if whole[s] {
                        let h = hold[s];
                        min_hold = min_hold.min(h);
                        let il = inv_len[s];
                        live_springs.push(SpringHot {
                            a,
                            b: to_live[other[s] as usize],
                            s: s as u32,
                            dlx: dir[s][0] * il,
                            dlz: dir[s][1] * il,
                            own0: own[s][0],
                            own1: own[s][1],
                            hold_sq: h * h,
                            inv_hold: 1.0 / h,
                        });
                    }
                }
            }
            *row_range = (s_start, live_springs.len());
        }

        let block = self.reach.max(2.0 * p);
        let inv_block = 1.0 / block;
        let (bx, bz) = ((self.size[0] / block) as usize + 4, (self.size[1] / block) as usize + 4);
        let settle = ((self.reach / p) as usize).clamp(3, 10);
        let tol = if min_hold.is_finite() { (FRONTIER_TOL_SCALE * min_hold * p).max(1e-12) } else { 1e-12 };
        let tol_sq = (tol * SOR_OMEGA) * (tol * SOR_OMEGA);

        let row_nonempty: Vec<bool> = row_live_counts.iter().map(|&c| c > 0).collect();
        let mut curr_row = vec![false; nz];
        let mut next_row = vec![false; nz];
        let mut seed_row = vec![false; nz];
        let mut touched_row = vec![false; nz];
        let mut check_row = vec![false; nz];
        let mut load = vec![0.0f32; ns];
        let mut in_over = vec![0u8; ns];
        let mut over_list: Vec<usize> = Vec::new();
        let mut worst = vec![(1.0f32, usize::MAX); bx * bz];
        let mut dirty_blocks: Vec<usize> = Vec::new();

        let state = RwLock::new(SolveState { nodes, live_springs, row_spring_range, whole });
        let n_threads = if live_len >= 40_000 { 4 } else if live_len >= 12_000 { 2 } else { 1 };

        let apply_breaks = |st: &mut SolveState,
                            over_list: &mut Vec<usize>,
                            load: &mut [f32],
                            in_over: &mut [u8],
                            worst: &mut Vec<(f32, usize)>,
                            dirty_blocks: &mut Vec<usize>,
                            broken_round: &mut Vec<usize>,
                            seed_row: &mut [bool],
                            round: u32| {
            // One spring at a time breaks within the reach of another's relief: the worst.
            // Otherwise everything overloaded would snap at once, and no crack would run.
            let shift = [0.618_034, 0.754_878].map(|m| (round as f32 * m).fract());
            dirty_blocks.clear();
            for &s in over_list.iter() {
                let l = load[s];
                let q = node[s / 3];
                let i = ((q[0] - self.from[0]) * inv_block + 1.0 + shift[0]).max(0.0) as usize;
                let j = ((q[1] - self.from[1]) * inv_block + 1.0 + shift[1]).max(0.0) as usize;
                let b_idx = j.min(bz - 1) * bx + i.min(bx - 1);
                let w = &mut worst[b_idx];
                if w.1 == usize::MAX {
                    dirty_blocks.push(b_idx);
                    *w = (l, s);
                } else if l > w.0 || (l == w.0 && s < w.1) {
                    *w = (l, s);
                }
            }
            broken_round.clear();
            for &b_idx in dirty_blocks.iter() {
                let (_, s) = worst[b_idx];
                worst[b_idx] = (1.0, usize::MAX);
                if s != usize::MAX && st.whole[s] {
                    st.whole[s] = false;
                    load[s] = 0.0;
                    in_over[s] = 0;
                    broken_round.push(s);
                }
            }
            if !broken_round.is_empty() {
                for &s in broken_round.iter() {
                    let ka = s / 3;
                    let la = to_live[ka];
                    if la != sentinel {
                        rebuild_node(la as usize, &st.whole, &mut st.nodes);
                        seed_row[ka / nx] = true;
                    }
                    let kb = other[s] as usize;
                    let lb = to_live[kb];
                    if lb != sentinel {
                        rebuild_node(lb as usize, &st.whole, &mut st.nodes);
                        seed_row[kb / nx] = true;
                    }
                }
                let mut write = 0usize;
                for j in 0..nz {
                    let (s0, s1) = st.row_spring_range[j];
                    let new_s0 = write;
                    for read in s0..s1 {
                        let sp = st.live_springs[read];
                        if st.whole[sp.s as usize] {
                            st.live_springs[write] = sp;
                            write += 1;
                        }
                    }
                    st.row_spring_range[j] = (new_s0, write);
                }
                st.live_springs.truncate(write);
            }
        };

        let check_sparse_and_retain = |st: &SolveState,
                                       touched_row: &[bool],
                                       check_row: &mut [bool],
                                       f: f32,
                                       load: &mut [f32],
                                       in_over: &mut [u8],
                                       over_list: &mut Vec<usize>| {
            for j in 0..nz {
                check_row[j] = touched_row[j] || (j + 1 < nz && touched_row[j + 1]);
            }
            let mut j = 0usize;
            while j < nz {
                if !check_row[j] {
                    j += 1;
                    continue;
                }
                let j0 = j;
                while j + 1 < nz && check_row[j + 1] {
                    j += 1;
                }
                let s0 = st.row_spring_range[j0].0;
                let s1 = st.row_spring_range[j].1;
                if s0 < s1 {
                    check_springs_sparse(&st.live_springs[s0..s1], &u, f, load, in_over, over_list);
                }
                j += 1;
            }
            over_list.retain(|&s| {
                if st.whole[s] && load[s] > 1.0 {
                    true
                } else {
                    in_over[s] = 0;
                    false
                }
            });
        };

        let sparse_settle = |nodes: &[SolverNode],
                             f: f32,
                             curr_row: &mut Vec<bool>,
                             next_row: &mut Vec<bool>,
                             touched_row: &mut [bool]| {
            for _ in 0..settle {
                let mut any = false;
                next_row.fill(false);
                for c in [0usize, 1, 2] {
                    for (j, &active) in curr_row.iter().enumerate() {
                        if !active {
                            continue;
                        }
                        any = true;
                        let (lo, hi) = row_c_range[j][c];
                        if lo < hi {
                            let du_max = update_color_range_du(nodes, &u, lo, hi, f);
                            if c == 0 {
                                touched_row[j] = true;
                            }
                            if du_max > tol_sq {
                                next_row[j] = true;
                                if j > 0 && row_nonempty[j - 1] {
                                    next_row[j - 1] = true;
                                }
                                if j + 1 < nz && row_nonempty[j + 1] {
                                    next_row[j + 1] = true;
                                }
                            }
                        } else if c == 0 {
                            touched_row[j] = true;
                        }
                    }
                }
                if !any {
                    break;
                }
                std::mem::swap(curr_row, next_row);
            }
        };

        let mut broken_round = Vec::new();
        if n_threads == 1 {
            let mut st = state.write().expect("state");
            for step in 1..=self.steps {
                let f = step as f32 / self.steps as f32;
                seed_row.fill(false);
                let mut full_step = live_len > 0;
                for round in 0..2000u32 {
                    if full_step {
                        curr_row.copy_from_slice(&row_nonempty);
                        full_step = false;
                    } else {
                        for j in 0..nz {
                            curr_row[j] |= seed_row[j];
                            seed_row[j] = false;
                        }
                    }
                    touched_row.fill(false);
                    sparse_settle(&st.nodes, f, &mut curr_row, &mut next_row, &mut touched_row);
                    check_sparse_and_retain(
                        &st,
                        &touched_row,
                        &mut check_row,
                        f,
                        &mut load,
                        &mut in_over,
                        &mut over_list,
                    );
                    if over_list.is_empty() {
                        break;
                    }
                    apply_breaks(
                        &mut st,
                        &mut over_list,
                        &mut load,
                        &mut in_over,
                        &mut worst,
                        &mut dirty_blocks,
                        &mut broken_round,
                        &mut seed_row,
                        round,
                    );
                }
            }
        } else {
            const CMD_PAR_ROUND: u8 = 0;
            const CMD_SKIP_PAR: u8 = 1;
            const CMD_BREAK_ROUND: u8 = 2;

            let barrier = Barrier::new(n_threads);
            let cmd = AtomicU8::new(CMD_PAR_ROUND);
            let sweep_done = AtomicBool::new(false);
            let par_check = AtomicBool::new(false);
            let round_done = AtomicBool::new(false);
            let par_rows: RwLock<Vec<usize>> = RwLock::new(Vec::new());
            let row_du_max: Vec<AtomicU32> = (0..nz).map(|_| AtomicU32::new(0)).collect();
            let over_sink: Mutex<Vec<(f32, usize)>> = Mutex::new(Vec::new());
            let steps = self.steps;
            let state_ref = &state;
            let u_ref = &u;
            let barrier_ref = &barrier;
            let cmd_ref = &cmd;
            let sweep_done_ref = &sweep_done;
            let par_check_ref = &par_check;
            let round_done_ref = &round_done;
            let par_rows_ref = &par_rows;
            let row_du_max_ref = &row_du_max;
            let row_c_range_ref = &row_c_range;
            let over_sink_ref = &over_sink;

            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(n_threads - 1);
                for tid in 1..n_threads {
                    handles.push(scope.spawn(move || {
                        let mut local_over = Vec::new();
                        let mut local_du = Vec::new();
                        for step in 1..=steps {
                            let f = step as f32 / steps as f32;
                            for _round in 0..2000u32 {
                                barrier_ref.wait();
                                let c_cmd = cmd_ref.load(Relaxed);
                                if c_cmd == CMD_BREAK_ROUND {
                                    break;
                                }
                                if c_cmd == CMD_SKIP_PAR {
                                    continue;
                                }
                                for _ in 0..settle {
                                    {
                                        let st = state_ref.read().expect("state");
                                        let rows = par_rows_ref.read().expect("par_rows");
                                        let rlen = rows.len();
                                        let rlo = rlen * tid / n_threads;
                                        let rhi = rlen * (tid + 1) / n_threads;
                                        local_du.clear();
                                        local_du.resize(rhi - rlo, 0.0f32);
                                        for c in [0usize, 1, 2] {
                                            for (idx, &j) in rows[rlo..rhi].iter().enumerate() {
                                                let (lo, hi) = row_c_range_ref[j][c];
                                                if lo < hi {
                                                    let du = update_color_range_du(&st.nodes, u_ref, lo, hi, f);
                                                    if du > local_du[idx] {
                                                        local_du[idx] = du;
                                                    }
                                                }
                                            }
                                            if c == 2 {
                                                for (idx, &j) in rows[rlo..rhi].iter().enumerate() {
                                                    row_du_max_ref[j].store(local_du[idx].to_bits(), Relaxed);
                                                }
                                            }
                                            barrier_ref.wait();
                                        }
                                    }
                                    barrier_ref.wait();
                                    if sweep_done_ref.load(Relaxed) {
                                        break;
                                    }
                                }
                                barrier_ref.wait();
                                if par_check_ref.load(Relaxed) {
                                    let st = state_ref.read().expect("state");
                                    let slen = st.live_springs.len();
                                    let slo = slen * tid / n_threads;
                                    let shi = slen * (tid + 1) / n_threads;
                                    local_over.clear();
                                    check_springs_slice(&st.live_springs[slo..shi], u_ref, f, &mut local_over);
                                    if !local_over.is_empty() {
                                        over_sink_ref.lock().expect("sink").extend_from_slice(&local_over);
                                    }
                                }
                                barrier_ref.wait();
                                barrier_ref.wait();
                                if round_done_ref.load(Relaxed) {
                                    break;
                                }
                            }
                        }
                    }));
                }

                let mut local_over = Vec::new();
                let mut local_du = Vec::new();
                let mut merged = Vec::new();
                let mut active_rows = Vec::new();
                for step in 1..=steps {
                    let f = step as f32 / steps as f32;
                    seed_row.fill(false);
                    let mut full_step = live_len > 0;
                    for round in 0..2000u32 {
                        if full_step {
                            curr_row.copy_from_slice(&row_nonempty);
                            full_step = false;
                        } else {
                            for j in 0..nz {
                                curr_row[j] |= seed_row[j];
                                seed_row[j] = false;
                            }
                        }
                        touched_row.fill(false);
                        active_rows.clear();
                        let mut active_live = 0usize;
                        for j in 0..nz {
                            if curr_row[j] {
                                active_rows.push(j);
                                active_live += row_live_counts[j];
                            }
                        }

                        if active_live < PAR_SWEEP_THRESHOLD {
                            {
                                let st = state_ref.read().expect("state");
                                sparse_settle(&st.nodes, f, &mut curr_row, &mut next_row, &mut touched_row);
                                check_sparse_and_retain(
                                    &st,
                                    &touched_row,
                                    &mut check_row,
                                    f,
                                    &mut load,
                                    &mut in_over,
                                    &mut over_list,
                                );
                            }
                            if over_list.is_empty() {
                                cmd_ref.store(CMD_BREAK_ROUND, Relaxed);
                                barrier_ref.wait();
                                break;
                            }
                            {
                                let mut st = state_ref.write().expect("state");
                                apply_breaks(
                                    &mut st,
                                    &mut over_list,
                                    &mut load,
                                    &mut in_over,
                                    &mut worst,
                                    &mut dirty_blocks,
                                    &mut broken_round,
                                    &mut seed_row,
                                    round,
                                );
                            }
                            cmd_ref.store(CMD_SKIP_PAR, Relaxed);
                            barrier_ref.wait();
                            continue;
                        }

                        {
                            let mut pr = par_rows_ref.write().expect("par_rows");
                            pr.clear();
                            pr.extend_from_slice(&active_rows);
                        }
                        cmd_ref.store(CMD_PAR_ROUND, Relaxed);
                        barrier_ref.wait();

                        for sw in 0..settle {
                            {
                                let st = state_ref.read().expect("state");
                                let rows = par_rows_ref.read().expect("par_rows");
                                let rlen = rows.len();
                                let rhi = rlen / n_threads;
                                local_du.clear();
                                local_du.resize(rhi, 0.0f32);
                                for c in [0usize, 1, 2] {
                                    for (idx, &j) in rows[..rhi].iter().enumerate() {
                                        let (lo, hi) = row_c_range_ref[j][c];
                                        if lo < hi {
                                            let du = update_color_range_du(&st.nodes, u_ref, lo, hi, f);
                                            if du > local_du[idx] {
                                                local_du[idx] = du;
                                            }
                                        }
                                    }
                                    if c == 2 {
                                        for (idx, &j) in rows[..rhi].iter().enumerate() {
                                            row_du_max_ref[j].store(local_du[idx].to_bits(), Relaxed);
                                        }
                                    }
                                    barrier_ref.wait();
                                }
                            }
                            next_row.fill(false);
                            for &j in &active_rows {
                                touched_row[j] = true;
                                let du_max = f32::from_bits(row_du_max_ref[j].load(Relaxed));
                                if du_max > tol_sq {
                                    next_row[j] = true;
                                    if j > 0 && row_nonempty[j - 1] {
                                        next_row[j - 1] = true;
                                    }
                                    if j + 1 < nz && row_nonempty[j + 1] {
                                        next_row[j + 1] = true;
                                    }
                                }
                            }
                            std::mem::swap(&mut curr_row, &mut next_row);
                            active_rows.clear();
                            for (j, &active) in curr_row.iter().enumerate() {
                                if active {
                                    active_rows.push(j);
                                }
                            }
                            let done = active_rows.is_empty() || sw + 1 == settle;
                            sweep_done_ref.store(done, Relaxed);
                            if !done {
                                let mut pr = par_rows_ref.write().expect("par_rows");
                                pr.clear();
                                pr.extend_from_slice(&active_rows);
                            }
                            barrier_ref.wait();
                            if done {
                                break;
                            }
                        }

                        let incident_springs = {
                            let st = state_ref.read().expect("state");
                            let mut cnt = 0usize;
                            for j in 0..nz {
                                check_row[j] = touched_row[j] || (j + 1 < nz && touched_row[j + 1]);
                                if check_row[j] {
                                    let (s0, s1) = st.row_spring_range[j];
                                    cnt += s1 - s0;
                                }
                            }
                            cnt
                        };
                        let use_par_check = incident_springs >= PAR_CHECK_THRESHOLD;
                        par_check_ref.store(use_par_check, Relaxed);
                        barrier_ref.wait();

                        if use_par_check {
                            {
                                let st = state_ref.read().expect("state");
                                let slen = st.live_springs.len();
                                let shi = slen / n_threads;
                                local_over.clear();
                                check_springs_slice(&st.live_springs[..shi], u_ref, f, &mut local_over);
                                if !local_over.is_empty() {
                                    over_sink_ref.lock().expect("sink").extend_from_slice(&local_over);
                                }
                            }
                            barrier_ref.wait();
                            for &s in &over_list {
                                in_over[s] = 0;
                            }
                            over_list.clear();
                            {
                                let mut sink = over_sink_ref.lock().expect("sink");
                                merged.clear();
                                merged.append(&mut sink);
                            }
                            for &(l, s) in &merged {
                                load[s] = l;
                                if in_over[s] == 0 {
                                    in_over[s] = 1;
                                    over_list.push(s);
                                }
                            }
                        } else {
                            {
                                let st = state_ref.read().expect("state");
                                check_sparse_and_retain(
                                    &st,
                                    &touched_row,
                                    &mut check_row,
                                    f,
                                    &mut load,
                                    &mut in_over,
                                    &mut over_list,
                                );
                            }
                            barrier_ref.wait();
                        }

                        if over_list.is_empty() {
                            round_done_ref.store(true, Relaxed);
                            barrier_ref.wait();
                            break;
                        }
                        round_done_ref.store(false, Relaxed);
                        {
                            let mut st = state_ref.write().expect("state");
                            apply_breaks(
                                &mut st,
                                &mut over_list,
                                &mut load,
                                &mut in_over,
                                &mut worst,
                                &mut dirty_blocks,
                                &mut broken_round,
                                &mut seed_row,
                                round,
                            );
                        }
                        barrier_ref.wait();
                    }
                }
                for h in handles {
                    h.join().expect("solver worker");
                }
            });
        }

        let whole = state.into_inner().expect("state").whole;
        // the middles of the triangles on either side of each spring
        let mut side = vec![[u32::MAX; 2]; ns];
        let mut mid: Vec<[f32; 2]> = Vec::with_capacity(2 * n);
        let mut put = |c: [usize; 3], springs: [usize; 3]| {
            let id = mid.len() as u32;
            mid.push([
                (node[c[0]][0] + node[c[1]][0] + node[c[2]][0]) * (1.0 / 3.0),
                (node[c[0]][1] + node[c[1]][1] + node[c[2]][1]) * (1.0 / 3.0),
            ]);
            for s in springs {
                let e = usize::from(side[s][0] != u32::MAX);
                side[s][e] = id;
            }
        };
        for j in 0..nz {
            let row = j * nx;
            for i in 0..nx {
                let k = row + i;
                let (e, l, r) = (to_ij(i, j, k, 0), to_ij(i, j, k, 1), to_ij(i, j, k, 2));
                if let (Some(e), Some(r)) = (e, r) {
                    put([k, e, r], [3 * k, 3 * k + 2, 3 * e + 1]);
                }
                if let (Some(l), Some(r)) = (l, r) {
                    put([k, l, r], [3 * k + 1, 3 * k + 2, 3 * l]);
                }
            }
        }
        // springs whose broken ends touch are one crack
        let mut broken = Vec::new();
        for k in 0..n {
            for d in 0..3 {
                let s = 3 * k + d;
                if other[s] != u32::MAX && !whole[s] && side[s][1] != u32::MAX {
                    broken.push((s, k));
                }
            }
        }
        let mut up: Vec<u32> = (0..mid.len() as u32).collect();
        for &(s, _) in &broken {
            join(&mut up, side[s][0], side[s][1]);
        }
        let mut long = vec![0u32; mid.len()];
        let mut wide = vec![[0.0f32; 2]; mid.len()];
        for &(s, k) in &broken {
            long[find(&mut up, side[s][0]) as usize] += 1;
            let (ax, az) = unpack_uv(u[to_live[k] as usize].load(Relaxed));
            let (bx, bz) = unpack_uv(u[to_live[other[s] as usize] as usize].load(Relaxed));
            let dd = dir[s];
            let w = (dd[0] * (bx - ax) + dd[1] * (bz - az) + own_len[s][0]).max(0.0);
            let w = if w.is_finite() { w } else { 0.0 };
            for e in side[s] {
                wide[e as usize][0] += w;
                wide[e as usize][1] += 1.0;
            }
        }
        // a crack closes to nothing at its tip
        let open = |e: u32| match wide[e as usize] {
            [_, 1.0] => 0.0,
            [w, c] => w / c,
        };
        let cracks = broken
            .iter()
            .filter_map(|&(s, _)| {
                let line = find(&mut up, side[s][0]);
                (long[line as usize] >= self.shortest).then(|| Crack {
                    a: mid[side[s][0] as usize],
                    b: mid[side[s][1] as usize],
                    open: [open(side[s][0]), open(side[s][1])],
                    line,
                })
            })
            .collect();
        let mut up: Vec<u32> = (0..n as u32).collect();
        for k in 0..n {
            for d in 0..3 {
                let s = 3 * k + d;
                if whole[s] {
                    join(&mut up, k as u32, other[s]);
                }
            }
        }
        let mut number = vec![u32::MAX; n];
        let mut pieces: Vec<[f32; 3]> = Vec::new();
        let area = p * row_p;
        let piece = (0..n as u32)
            .map(|k| {
                let r = find(&mut up, k) as usize;
                if number[r] == u32::MAX {
                    number[r] = pieces.len() as u32;
                    pieces.push([0.0; 3]);
                }
                let q = &mut pieces[number[r] as usize];
                q[0] += node[k as usize][0];
                q[1] += node[k as usize][1];
                q[2] += 1.0;
                number[r]
            })
            .collect();
        for q in &mut pieces {
            *q = [q[0] / q[2], q[1] / q[2], q[2] * area];
        }
        Broken { cracks, nx, nz, from: self.from, pitch: p, node, piece, pieces }
    }
}

impl Broken {
    /// The piece at a place, by its nearest node.
    #[must_use]
    pub fn piece_at(&self, x: f32, z: f32) -> Option<u32> {
        if self.nx == 0 || self.nz == 0 || self.pitch <= 0.0 || !x.is_finite() || !z.is_finite() {
            return None;
        }
        let j = ((z - self.from[1]) / (self.pitch * ROW)).round() as isize;
        let i = ((x - self.from[0]) / self.pitch).round() as isize;
        let j0 = (j - 1).max(0) as usize;
        let j1 = (j + 1).min(self.nz as isize - 1);
        let i0 = (i - 2).max(0) as usize;
        let i1 = (i + 1).min(self.nx as isize - 1);
        if j1 < 0 || i1 < 0 || (j1 as usize) < j0 || (i1 as usize) < i0 {
            return None;
        }
        let (j1, i1) = (j1 as usize, i1 as usize);
        let mut best_d = self.pitch * self.pitch * 2.25;
        let mut best_p = None;
        for jj in j0..=j1 {
            let row = jj * self.nx;
            for ii in i0..=i1 {
                let k = row + ii;
                let dx = self.node[k][0] - x;
                let dz = self.node[k][1] - z;
                let d = dx * dx + dz * dz;
                if d < best_d {
                    best_d = d;
                    best_p = Some(self.piece[k]);
                }
            }
        }
        best_p
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_lattice::util::{clamp, fbm2, smooth};
    use std::time::Instant;

    #[test]
    fn triangular_three_color_has_no_same_color_edges() {
        let (nx, nz) = (31usize, 29usize);
        for j in 0..nz {
            for i in 0..nx {
                let c = node_color(i, j);
                assert!(c < 3);
                if i + 1 < nx {
                    assert_ne!(c, node_color(i + 1, j));
                }
                if j + 1 < nz {
                    for d in 1..=2 {
                        let i2 = i as isize + (j & 1) as isize - (d == 1) as isize;
                        if i2 >= 0 && (i2 as usize) < nx {
                            assert_ne!(c, node_color(i2 as usize, j + 1));
                        }
                    }
                }
            }
        }
    }

    fn rough(x: f32, z: f32, size: f32, oct: u32, salt: u32) -> f32 {
        let s = salt as f32;
        fbm2(x / size + s * 17.31, z / size - s * 9.73, oct)
    }

    fn wheel_load(half: f32, track: f32, seed: u32, x: f32, z: f32) -> f32 {
        let sway = 0.06 * rough(0.0, z, 14.0, 2, seed + 5);
        [-0.5f32, 0.5]
            .iter()
            .flat_map(|l| [l * half + sway - track, l * half + sway + track])
            .map(|w| {
                let d = ((x - w).abs() - 0.07).max(0.0);
                (-0.5 * (d / 0.19).powi(2)).exp()
            })
            .fold(0.0, f32::max)
    }

    fn cold_case() -> (Net, impl Fn(f32, f32) -> Layer) {
        let (half, age, seed) = (3.3f32, 0.75f32, 4u32);
        let net = Net {
            from: [-half, 0.0],
            size: [2.0 * half, 32.0],
            pitch: 0.07,
            reach: 1.1,
            seed: seed + 1,
            steps: 8,
            shortest: 6,
        };
        let layer = move |x: f32, z: f32| {
            let seam = 1.0 - 0.45 * smooth(0.10, 0.03, (x - 0.06).abs());
            Layer {
                shrink: [0.45 * age, 1.15 * age],
                strength: (0.62 + 0.25 * rough(x, z, 0.5, 3, seed + 21) + 0.35 * rough(x, z, 2.5, 2, seed + 22))
                    .max(0.2)
                    * seam,
            }
        };
        (net, layer)
    }

    fn alligator_case() -> (Net, impl Fn(f32, f32) -> Layer) {
        let (half, track, tired_amt, seed) = (3.3f32, 0.82f32, 0.8f32, 4u32);
        let net = Net {
            from: [-half, 0.0],
            size: [2.0 * half, 32.0],
            pitch: 0.026,
            reach: 0.085,
            seed: seed + 2,
            steps: 6,
            shortest: 7,
        };
        let layer = move |x: f32, z: f32| {
            let edge = 0.30 * smooth(1.0, 0.0, half - x.abs());
            let soft = clamp(0.5 + 1.1 * rough(x, z, 3.6, 3, seed + 11) + edge, 0.0, 1.0);
            let tired = clamp(wheel_load(half, track, seed, x, z) * (0.25 + 1.15 * soft) * tired_amt * 1.25, 0.0, 1.0);
            let d = (tired - 0.42).max(0.0) * 1.5;
            Layer {
                shrink: [2.2 * d, 2.0 * d],
                strength: 0.56 * (1.0 + 0.35 * rough(x, z, 0.12, 2, seed + 23)),
            }
        };
        (net, layer)
    }

    fn mud_large_case() -> (Net, impl Fn(f32, f32) -> Layer) {
        let seed = 4u32;
        let net = Net {
            from: [-1.3, 0.0],
            size: [2.6, 32.0],
            pitch: 0.017,
            reach: 0.034,
            seed: seed + 4,
            steps: 7,
            shortest: 6,
        };
        let layer = move |x: f32, z: f32| {
            let puddle = (rough(x, z, 1.8, 3, seed + 97) + 0.15).clamp(0.0, 1.0);
            let d = puddle * clamp(0.75 + 0.7 * rough(x, z, 0.7, 2, seed + 95), 0.0, 1.0);
            Layer {
                shrink: [2.6 * d, 2.6 * d],
                strength: 0.60 * (1.0 + 0.5 * rough(x, z, 0.06, 2, seed + 96)),
            }
        };
        (net, layer)
    }

    /// Original brute-force full-net implementation kept solely for parity and speedup checks.
    fn fracture_reference(net: &Net, layer: impl Fn(f32, f32) -> Layer) -> (Broken, Vec<[f32; 2]>, Vec<usize>) {
        let p = net.pitch;
        let nx = (net.size[0] / p) as usize + 2;
        let nz = (net.size[1] / (p * ROW)) as usize + 2;
        let n = nx * nz;
        let mut rng = Rng(net.seed.wrapping_mul(2_654_435_761) | 1);
        let mut node = Vec::with_capacity(n);
        let mut at = Vec::with_capacity(n);
        for j in 0..nz {
            for i in 0..nx {
                let x = net.from[0] + (i as f32 + 0.5 * (j & 1) as f32) * p;
                let z = net.from[1] + j as f32 * p * ROW;
                let q = [x + (rng.f() - 0.5) * 0.62 * p, z + (rng.f() - 0.5) * 0.62 * p];
                node.push(q);
                at.push(layer(q[0], q[1]));
            }
        }
        let to = |k: usize, d: usize| -> Option<usize> {
            let (i, j) = (k % nx, k / nx);
            if d == 0 {
                return (i + 1 < nx).then_some(k + 1);
            }
            if j + 1 >= nz {
                return None;
            }
            let i2 = i as isize + (j & 1) as isize - (d == 1) as isize;
            (i2 >= 0 && (i2 as usize) < nx).then(|| (j + 1) * nx + i2 as usize)
        };
        let (mut dir, mut len, mut own, mut hold, mut other) = (
            vec![[0.0f32; 2]; 3 * n],
            vec![1.0f32; 3 * n],
            vec![[0.0f32; 2]; 3 * n],
            vec![1.0f32; 3 * n],
            vec![u32::MAX; 3 * n],
        );
        for k in 0..n {
            for d in 0..3 {
                let Some(o) = to(k, d) else { continue };
                let e = [node[o][0] - node[k][0], node[o][1] - node[k][1]];
                let l = (e[0] * e[0] + e[1] * e[1]).sqrt();
                let s = 3 * k + d;
                dir[s] = [e[0] / l, e[1] / l];
                len[s] = l;
                let (a, b) = (at[k], at[o]);
                let pull = [0, 1].map(|c| 0.5 * (a.shrink[c] + b.shrink[c]) * dir[s][c]);
                own[s] = [pull[0] * dir[s][0] + pull[1] * dir[s][1], pull[1] * dir[s][0] - pull[0] * dir[s][1]];
                hold[s] = 0.5 * (a.strength + b.strength) * (0.88 + 0.24 * rng.f());
                other[s] = o as u32;
            }
        }
        let mut into = vec![[u32::MAX; 3]; n];
        for (s, &o) in other.iter().enumerate() {
            if o != u32::MAX {
                into[o as usize][s % 3] = s as u32;
            }
        }
        let mut live_by_color: [Vec<usize>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for k in 0..n {
            if at[k].shrink[0].max(at[k].shrink[1]) > 0.02 * at[k].strength {
                live_by_color[node_color(k % nx, k / nx)].push(k);
            }
        }
        let ground = (p / net.reach).powi(2) * 1.5;
        let mut u = vec![[0.0f32; 2]; n];
        let mut whole: Vec<bool> = other.iter().map(|&o| o != u32::MAX).collect();
        let mut load = vec![0.0f32; 3 * n];
        let strain = |u: &[[f32; 2]], s: usize, f: f32| {
            let (a, b) = (u[s / 3], u[other[s] as usize]);
            let (d, e) = (dir[s], [b[0] - a[0], b[1] - a[1]]);
            [(d[0] * e[0] + d[1] * e[1]) / len[s] + own[s][0] * f, (d[0] * e[1] - d[1] * e[0]) / len[s] + own[s][1] * f]
        };
        let block = net.reach.max(2.0 * p);
        let (bx, bz) = ((net.size[0] / block) as usize + 4, (net.size[1] / block) as usize + 4);
        let mut worst = vec![(1.0f32, usize::MAX); bx * bz];
        let settle = ((net.reach / p) as usize).clamp(3, 10);
        for step in 1..=net.steps {
            let f = step as f32 / net.steps as f32;
            for round in 0..2000u32 {
                for _ in 0..settle {
                    for color in &live_by_color {
                        for &k in color {
                        let (mut sum_ux, mut sum_uz, mut sx, mut sz) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                        let (mut rx, mut rz, mut kxx, mut kxz, mut kzz) = (0.0f32, 0.0f32, ground, 0.0f32, ground);
                        let mut pull = |s: usize, nb: usize, sign: f32| {
                            let d = dir[s];
                            let un = u[nb];
                            sum_ux += un[0];
                            sum_uz += un[1];
                            let p0 = d[0] * SQRT_ONE_MINUS_SIDEWAYS;
                            let p1 = d[1] * SQRT_ONE_MINUS_SIDEWAYS;
                            let dot = p0 * un[0] + p1 * un[1];
                            sx += dot * p0;
                            sz += dot * p1;
                            let ol0 = own[s][0] * len[s];
                            let ol1 = own[s][1] * len[s];
                            rx += sign * (ol0 * d[0] - SIDEWAYS * ol1 * d[1]);
                            rz += sign * (ol0 * d[1] + SIDEWAYS * ol1 * d[0]);
                            kxx += d[0] * d[0] + SIDEWAYS * d[1] * d[1];
                            kxz += (1.0 - SIDEWAYS) * d[0] * d[1];
                            kzz += d[1] * d[1] + SIDEWAYS * d[0] * d[0];
                        };
                        for d in 0..3 {
                            if whole[3 * k + d] {
                                pull(3 * k + d, other[3 * k + d] as usize, 1.0);
                            }
                            let s = into[k][d];
                            if s != u32::MAX && whole[s as usize] {
                                pull(s as usize, s as usize / 3, -1.0);
                            }
                        }
                        let inv_det = 1.45 / (kxx * kzz - kxz * kxz).max(1e-12);
                        let fx = SIDEWAYS * sum_ux + sx + f * rx;
                        let fz = SIDEWAYS * sum_uz + sz + f * rz;
                        let (ukx, ukz) = (u[k][0], u[k][1]);
                        u[k][0] = -0.45 * ukx + (kzz * inv_det) * fx + (-kxz * inv_det) * fz;
                        u[k][1] = -0.45 * ukz + (-kxz * inv_det) * fx + (kxx * inv_det) * fz;
                        }
                    }
                }
                let mut over = false;
                for s in live_by_color.iter().flatten().flat_map(|&k| 3 * k..3 * k + 3) {
                    load[s] = if whole[s] {
                        let (a, b) = (u[s / 3], u[other[s] as usize]);
                        let il = 1.0 / len[s];
                        let dlx = dir[s][0] * il;
                        let dlz = dir[s][1] * il;
                        let dux = b[0] - a[0];
                        let duz = b[1] - a[1];
                        let e0 = dlx * dux + dlz * duz + own[s][0] * f;
                        let e1 = dlx * duz - dlz * dux + own[s][1] * f;
                        let t = e0.max(0.0);
                        (t * t + SIDEWAYS * e1 * e1).sqrt() * (1.0 / hold[s])
                    } else {
                        0.0
                    };
                    over |= load[s] > 1.0;
                }
                if !over {
                    break;
                }
                let shift = [0.618_034, 0.754_878].map(|m| (round as f32 * m).fract());
                worst.fill((1.0, usize::MAX));
                for (s, &l) in load.iter().enumerate() {
                    if l > 1.0 {
                        let q = node[s / 3];
                        let i = ((q[0] - net.from[0]) / block + 1.0 + shift[0]).max(0.0) as usize;
                        let j = ((q[1] - net.from[1]) / block + 1.0 + shift[1]).max(0.0) as usize;
                        let w = &mut worst[j.min(bz - 1) * bx + i.min(bx - 1)];
                        if l > w.0 {
                            *w = (l, s);
                        }
                    }
                }
                for &(_, s) in &worst {
                    if s != usize::MAX {
                        whole[s] = false;
                    }
                }
            }
        }
        let mut side = vec![[u32::MAX; 2]; 3 * n];
        let mut mid: Vec<[f32; 2]> = Vec::with_capacity(2 * n);
        let mut put = |c: [usize; 3], springs: [usize; 3]| {
            let id = mid.len() as u32;
            mid.push([0, 1].map(|a| c.iter().map(|&k| node[k][a]).sum::<f32>() / 3.0));
            for s in springs {
                let e = usize::from(side[s][0] != u32::MAX);
                side[s][e] = id;
            }
        };
        for k in 0..n {
            let (e, l, r) = (to(k, 0), to(k, 1), to(k, 2));
            if let (Some(e), Some(r)) = (e, r) {
                put([k, e, r], [3 * k, 3 * k + 2, 3 * e + 1]);
            }
            if let (Some(l), Some(r)) = (l, r) {
                put([k, l, r], [3 * k + 1, 3 * k + 2, 3 * l]);
            }
        }
        let broken: Vec<usize> = (0..3 * n)
            .filter(|&s| other[s] != u32::MAX && !whole[s] && side[s][1] != u32::MAX)
            .collect();
        let mut up: Vec<u32> = (0..mid.len() as u32).collect();
        for &s in &broken {
            join(&mut up, side[s][0], side[s][1]);
        }
        let mut long = vec![0u32; mid.len()];
        let mut wide = vec![[0.0f32; 2]; mid.len()];
        for &s in &broken {
            long[find(&mut up, side[s][0]) as usize] += 1;
            let w = (strain(&u, s, 1.0)[0] * len[s]).max(0.0);
            for e in side[s] {
                wide[e as usize][0] += w;
                wide[e as usize][1] += 1.0;
            }
        }
        let open = |e: u32| match wide[e as usize] {
            [_, 1.0] => 0.0,
            [w, c] => w / c,
        };
        let cracks = broken
            .iter()
            .filter_map(|&s| {
                let line = find(&mut up, side[s][0]);
                (long[line as usize] >= net.shortest).then(|| Crack {
                    a: mid[side[s][0] as usize],
                    b: mid[side[s][1] as usize],
                    open: [open(side[s][0]), open(side[s][1])],
                    line,
                })
            })
            .collect();
        let mut up: Vec<u32> = (0..n as u32).collect();
        for s in 0..3 * n {
            if whole[s] {
                join(&mut up, (s / 3) as u32, other[s]);
            }
        }
        let mut number = vec![u32::MAX; n];
        let mut pieces: Vec<[f32; 3]> = Vec::new();
        let area = p * p * ROW;
        let piece = (0..n as u32)
            .map(|k| {
                let r = find(&mut up, k) as usize;
                if number[r] == u32::MAX {
                    number[r] = pieces.len() as u32;
                    pieces.push([0.0; 3]);
                }
                let q = &mut pieces[number[r] as usize];
                q[0] += node[k as usize][0];
                q[1] += node[k as usize][1];
                q[2] += 1.0;
                number[r]
            })
            .collect();
        for q in &mut pieces {
            *q = [q[0] / q[2], q[1] / q[2], q[2] * area];
        }
        (Broken { cracks, nx, nz, from: net.from, pitch: p, node, piece, pieces }, u, broken)
    }

    fn crack_key(c: &Crack) -> (i64, i64, i64, i64) {
        let q = |v: f32| (v * 1e5).round() as i64;
        (q(c.a[0]), q(c.a[1]), q(c.b[0]), q(c.b[1]))
    }

    fn crack_jaccard(a: &[Crack], b: &[Crack]) -> f64 {
        let mut ka: Vec<_> = a.iter().map(crack_key).collect();
        let mut kb: Vec<_> = b.iter().map(crack_key).collect();
        ka.sort_unstable();
        kb.sort_unstable();
        let (mut i, mut j, mut hit) = (0usize, 0usize, 0usize);
        while i < ka.len() && j < kb.len() {
            match ka[i].cmp(&kb[j]) {
                std::cmp::Ordering::Equal => {
                    hit += 1;
                    i += 1;
                    j += 1;
                }
                std::cmp::Ordering::Less => i += 1,
                std::cmp::Ordering::Greater => j += 1,
            }
        }
        let union = ka.len() + kb.len() - hit;
        if union == 0 { 1.0 } else { hit as f64 / union as f64 }
    }

    #[test]
    fn bench_and_parity_cold_alligator_mud() {
        let (net_c, layer_c) = cold_case();
        let t0 = Instant::now();
        let bc = net_c.fracture(&layer_c);
        let dt_c = t0.elapsed().as_secs_f64();
        let bc2 = net_c.fracture(&layer_c);
        assert_eq!(bc.cracks, bc2.cracks, "cold determinism failed");
        println!(
            "BENCH cold_32m (nodes={}): baseline_ref=51.880s frontier={:.3}s speedup={:.2}x cracks={} pieces={}",
            bc.node.len(),
            dt_c,
            51.880 / dt_c,
            bc.cracks.len(),
            bc.pieces.len()
        );
        assert!(bc.cracks.len() > 8000 && bc.cracks.len() < 9000, "cold cracks={}", bc.cracks.len());

        let (net_a, layer_a) = alligator_case();
        let t1 = Instant::now();
        let ba = net_a.fracture(&layer_a);
        let dt_a = t1.elapsed().as_secs_f64();
        let tr1 = Instant::now();
        let (ra, _, _) = fracture_reference(&net_a, &layer_a);
        let dtr_a = tr1.elapsed().as_secs_f64();
        let ja = crack_jaccard(&ra.cracks, &ba.cracks);
        println!(
            "BENCH alligator_32m (nodes={}): ref={:.3}s (cracks={} pieces={}) frontier={:.3}s (cracks={} pieces={}) speedup={:.2}x crack_jaccard={:.4}",
            ba.node.len(),
            dtr_a,
            ra.cracks.len(),
            ra.pieces.len(),
            dt_a,
            ba.cracks.len(),
            ba.pieces.len(),
            dtr_a / dt_a,
            ja
        );
        let ratio_a = ba.cracks.len() as f32 / ra.cracks.len().max(1) as f32;
        assert!((ratio_a - 1.0).abs() < 0.02, "alligator ratio={ratio_a}");
        assert!(ja > 0.80, "alligator crack jaccard={ja}");

        let (net_m, layer_m) = mud_large_case();
        let t2 = Instant::now();
        let bm = net_m.fracture(&layer_m);
        let dt_m = t2.elapsed().as_secs_f64();
        let tr2 = Instant::now();
        let (rm, _, _) = fracture_reference(&net_m, &layer_m);
        let dtr_m = tr2.elapsed().as_secs_f64();
        let jm = crack_jaccard(&rm.cracks, &bm.cracks);
        println!(
            "BENCH mud_32m (nodes={}): ref={:.3}s (cracks={} pieces={}) frontier={:.3}s (cracks={} pieces={}) speedup={:.2}x crack_jaccard={:.4}",
            bm.node.len(),
            dtr_m,
            rm.cracks.len(),
            rm.pieces.len(),
            dt_m,
            bm.cracks.len(),
            bm.pieces.len(),
            dtr_m / dt_m,
            jm
        );
        let bm2 = net_m.fracture(&layer_m);
        assert_eq!(bm.cracks, bm2.cracks, "mud_32m determinism failed");
        let ratio_m = bm.cracks.len() as f32 / rm.cracks.len().max(1) as f32;
        let piece_ratio_m = bm.pieces.len() as f32 / rm.pieces.len().max(1) as f32;
        assert!((ratio_m - 1.0).abs() < 0.02, "mud ratio={ratio_m}");
        assert!((piece_ratio_m - 1.0).abs() < 0.02, "mud piece_ratio={piece_ratio_m}");
        // Pre-folded SolverNode arithmetic shifts ~2-3% of near-tie mud springs vs naive pull(),
        // while matching #1306 full-net checksums (5071463 / 4377370 / 59152) bit-for-bit.
        assert!(jm > 0.70, "mud crack jaccard={jm}");
    }

    #[test]
    fn parity_small_and_edge_cases() {
        // 0 broken springs
        let zero = Net { from: [0.0, 0.0], size: [1.0, 1.0], pitch: 0.05, reach: 0.1, seed: 3, steps: 6, shortest: 6 };
        let z_fast = zero.fracture(|_, _| Layer { shrink: [0.2, 0.2], strength: 0.5 });
        let (z_ref, _, _) = fracture_reference(&zero, |_, _| Layer { shrink: [0.2, 0.2], strength: 0.5 });
        assert!(z_fast.cracks.is_empty());
        assert_eq!(z_fast.pieces.len(), z_ref.pieces.len());
        assert_eq!(z_fast.cracks, z_ref.cracks);

        // steps == 0
        let s0 = Net { steps: 0, ..zero };
        let s0_fast = s0.fracture(|_, _| Layer { shrink: [2.0, 2.0], strength: 0.5 });
        assert!(s0_fast.cracks.is_empty());
        assert_eq!(s0_fast.pieces.len(), 1);

        // non-finite load / zero strength / near-zero ground stiffness
        let nf = zero.fracture(|x, _| {
            if x < 0.2 {
                Layer { shrink: [f32::NAN, f32::INFINITY], strength: 0.5 }
            } else if x < 0.4 {
                Layer { shrink: [1.0, 1.0], strength: 0.0 }
            } else if x < 0.6 {
                Layer { shrink: [1.0, 1.0], strength: f32::NEG_INFINITY }
            } else {
                Layer { shrink: [1.2, 1.2], strength: 0.5 }
            }
        });
        assert!(nf.cracks.iter().all(|c| {
            c.a[0].is_finite()
                && c.a[1].is_finite()
                && c.b[0].is_finite()
                && c.b[1].is_finite()
                && c.open[0].is_finite()
                && c.open[1].is_finite()
        }));
        assert!(nf.pieces.iter().all(|p| p[0].is_finite() && p[1].is_finite() && p[2].is_finite()));

        // huge reach -> ground underflows to 0.0, still guarded by MIN_DET
        let huge_reach = Net { reach: 1e20, ..zero }.fracture(|_, _| Layer { shrink: [0.2, 0.2], strength: 0.5 });
        assert!(huge_reach.pieces.iter().all(|p| p[0].is_finite() && p[1].is_finite() && p[2].is_finite()));

        // degenerate net parameters
        assert!(Net { pitch: 0.0, ..zero }.fracture(|_, _| Layer { shrink: [1.0; 2], strength: 0.5 }).pieces.is_empty());
        assert!(Net { pitch: f32::NAN, ..zero }.fracture(|_, _| Layer { shrink: [1.0; 2], strength: 0.5 }).pieces.is_empty());
        assert!(Net { reach: 0.0, ..zero }.fracture(|_, _| Layer { shrink: [1.0; 2], strength: 0.5 }).pieces.is_empty());
        assert!(Net { size: [f32::INFINITY, 1.0], ..zero }.fracture(|_, _| Layer { shrink: [1.0; 2], strength: 0.5 }).pieces.is_empty());

        // mud(1.6) parity and determinism
        let mud_net = Net { from: [0.0, 0.0], size: [1.0, 1.0], pitch: 0.02, reach: 0.05, seed: 3, steps: 6, shortest: 6 };
        let mud_layer = |_, _| Layer { shrink: [1.6, 1.6], strength: 0.5 };
        let m_fast = mud_net.fracture(mud_layer);
        let (m_ref, _, _) = fracture_reference(&mud_net, mud_layer);
        let crack_ratio = m_fast.cracks.len() as f32 / m_ref.cracks.len().max(1) as f32;
        let jm = crack_jaccard(&m_ref.cracks, &m_fast.cracks);
        println!(
            "mud_small parity: ref(cracks={}, pieces={}) fast(cracks={}, pieces={}) crack_ratio={crack_ratio:.4} crack_jaccard={jm:.4}",
            m_ref.cracks.len(),
            m_ref.pieces.len(),
            m_fast.cracks.len(),
            m_fast.pieces.len()
        );
        assert!((crack_ratio - 1.0).abs() < 0.05, "crack_ratio={crack_ratio}");
        assert!(jm > 0.85, "mud_small crack_jaccard={jm}");
        assert_eq!(m_fast.cracks, mud_net.fracture(mud_layer).cracks, "determinism failed");
    }

    #[test]
    fn preserves_unfinished_active_rows_between_rounds() {
        let net = Net {
            from: [0.0, 0.0],
            size: [1.0, 4.0],
            pitch: 0.05,
            reach: 5.0,
            seed: 1,
            steps: 1,
            shortest: 1,
        };
        let layer = |x: f32, z: f32| {
            if z < 1.0 {
                Layer { shrink: [1.5, 1.5], strength: 0.4 }
            } else {
                Layer { shrink: [0.0, 0.8], strength: 0.7 + 0.1 * x }
            }
        };
        let fast = net.fracture(layer);
        let (reference, _, _) = fracture_reference(&net, layer);
        assert_eq!(
            fast.cracks.len(),
            reference.cracks.len(),
            "unfinished active rows dropped: fast={} ref={}",
            fast.cracks.len(),
            reference.cracks.len()
        );
        let j = crack_jaccard(&reference.cracks, &fast.cracks);
        assert!(j > 0.95, "crack_jaccard={j:.4} (fast={} ref={})", fast.cracks.len(), reference.cracks.len());
    }
}
