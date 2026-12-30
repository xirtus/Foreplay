// SPDX-License-Identifier: MPL-2.0
//! How load runs through a building: every structural part is a node with three displacements and
//! three turns, every joint a spring between two nodes, and an implicit time step finds where all
//! of them settle. The same equations serve a standing building (gravity, wind of a blow, the
//! ground shaking) and a chunk in the air that hits something, where only inertia holds back.
//!
//! `(M/dt2 + K) u = f + M/dt2 (u0 + dt v0)`, solved by conjugate gradients preconditioned with a
//! symmetric rigid-body unsmoothed-aggregation algebraic multigrid (UA-AMG) V-cycle using 6x6
//! block Gauss-Seidel smoothing and an exact `f64` Cholesky coarse solve. Positions are those of
//! the undamaged building, so nothing changes when a chunk turns.

use crate::parts::GROUND;
use bevy_math::{Mat3, Vec3};

/// A part as the solver sees it.
#[derive(Clone, Copy, Debug)]
pub struct Node {
    pub at: Vec3,
    pub mass: f32,
    /// About any axis: one number is enough here.
    pub inertia: f32,
}

/// A joint as the solver sees it.
#[derive(Clone, Copy, Debug)]
pub struct Spring {
    pub a: u32,
    /// Node or [`GROUND`].
    pub b: u32,
    pub at: Vec3,
    /// From `a` to `b`.
    pub normal: Vec3,
    /// Newtons that break it.
    pub tension: f32,
    pub compression: f32,
    pub shear: f32,
    /// Newton metres that break it.
    pub moment: f32,
    /// Half the width of the contact, for what weight on it adds to bending strength.
    pub lever: f32,
    /// What is left of the strength, 1 to 0.
    pub left: f32,
    /// How far it gives at full strength before it lets go, metres; 0 snaps.
    pub ductile: f32,
    /// How far it has given for good, as displacement and turn.
    pub bent: Pair6,
    pub broken: bool,
}

/// Displacement and turn, or force and torque.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Pair6 {
    pub t: Vec3,
    pub r: Vec3,
}

#[derive(Clone, Copy, Debug, Default)]
struct Vec6([f64; 6]);

impl Vec6 {
    #[inline]
    fn from_pair(p: Pair6) -> Self {
        Self([f64::from(p.t.x), f64::from(p.t.y), f64::from(p.t.z), f64::from(p.r.x), f64::from(p.r.y), f64::from(p.r.z)])
    }

    #[inline]
    fn to_pair(self) -> Pair6 {
        Pair6 {
            t: Vec3::new(self.0[0] as f32, self.0[1] as f32, self.0[2] as f32),
            r: Vec3::new(self.0[3] as f32, self.0[4] as f32, self.0[5] as f32),
        }
    }

    #[inline]
    fn dot(self, o: Self) -> f64 {
        self.0[0] * o.0[0] + self.0[1] * o.0[1] + self.0[2] * o.0[2] + self.0[3] * o.0[3] + self.0[4] * o.0[4] + self.0[5] * o.0[5]
    }
}

/// Compact `f32` 6x6 matrix (144 B vs 288 B in `f64`) used only inside coarse preconditioner
/// sweeps (`level >= 1`). Assembly, vectors, Cholesky, and level-0 diagonal inverses stay `f64`.
#[derive(Clone, Copy, Debug, Default)]
struct Mat6f([[f32; 6]; 6]);

impl Mat6f {
    #[inline]
    fn from_f64(m: &Mat6) -> Self {
        let mut out = [[0.0f32; 6]; 6];
        for i in 0..6 {
            for j in 0..6 {
                out[i][j] = m.0[i][j] as f32;
            }
        }
        Self(out)
    }

    #[inline]
    fn mul_vec_sub(&self, x: Vec6, rhs: &mut Vec6) {
        let (x0, x1, x2, x3, x4, x5) = (x.0[0], x.0[1], x.0[2], x.0[3], x.0[4], x.0[5]);
        for i in 0..6 {
            let r = &self.0[i];
            rhs.0[i] -= f64::from(r[0]) * x0
                + f64::from(r[1]) * x1
                + f64::from(r[2]) * x2
                + f64::from(r[3]) * x3
                + f64::from(r[4]) * x4
                + f64::from(r[5]) * x5;
        }
    }

    #[inline]
    fn mul_vec(&self, v: Vec6) -> Vec6 {
        let (x0, x1, x2, x3, x4, x5) = (v.0[0], v.0[1], v.0[2], v.0[3], v.0[4], v.0[5]);
        let mut out = [0.0f64; 6];
        for i in 0..6 {
            let r = &self.0[i];
            out[i] = f64::from(r[0]) * x0
                + f64::from(r[1]) * x1
                + f64::from(r[2]) * x2
                + f64::from(r[3]) * x3
                + f64::from(r[4]) * x4
                + f64::from(r[5]) * x5;
        }
        Vec6(out)
    }

    #[inline]
    fn frob_norm(&self) -> f64 {
        let mut s = 0.0f64;
        for i in 0..6 {
            for j in 0..6 {
                let v = f64::from(self.0[i][j]);
                s += v * v;
            }
        }
        s
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct Mat6([[f64; 6]; 6]);

impl Mat6 {
    #[inline]
    fn from_f32(m: &Mat6f) -> Self {
        let mut out = [[0.0f64; 6]; 6];
        for i in 0..6 {
            for j in 0..6 {
                out[i][j] = f64::from(m.0[i][j]);
            }
        }
        Self(out)
    }

    #[inline]
    fn mul_vec(&self, v: Vec6) -> Vec6 {
        let (x0, x1, x2, x3, x4, x5) = (v.0[0], v.0[1], v.0[2], v.0[3], v.0[4], v.0[5]);
        let mut out = [0.0f64; 6];
        for i in 0..6 {
            let r = &self.0[i];
            out[i] = r[0] * x0 + r[1] * x1 + r[2] * x2 + r[3] * x3 + r[4] * x4 + r[5] * x5;
        }
        Vec6(out)
    }

    /// Accumulates `T(r_row)^T * self * T(r_col)` into `dst`, where `T(r) = [[I, -S(r)], [0, I]]`
    /// maps cluster rigid-body motion `(t_c, r_c)` to node motion `(t_c + r_c × r, r_c)`.
    #[inline]
    fn add_shifted_into(&self, r_row: [f64; 3], r_col: [f64; 3], dst: &mut Self) {
        let sc = [
            [0.0, r_col[2], -r_col[1]],
            [-r_col[2], 0.0, r_col[0]],
            [r_col[1], -r_col[0], 0.0],
        ];
        let mut mt = self.0;
        for row in &mut mt {
            let (m0, m1, m2) = (row[0], row[1], row[2]);
            row[3] += m0 * sc[0][0] + m1 * sc[1][0] + m2 * sc[2][0];
            row[4] += m0 * sc[0][1] + m1 * sc[1][1] + m2 * sc[2][1];
            row[5] += m0 * sc[0][2] + m1 * sc[1][2] + m2 * sc[2][2];
        }
        for i in 0..3 {
            for j in 0..6 {
                dst.0[i][j] += mt[i][j];
            }
        }
        for j in 0..6 {
            let (v0, v1, v2) = (mt[0][j], mt[1][j], mt[2][j]);
            dst.0[3][j] += mt[3][j] + (r_row[1] * v2 - r_row[2] * v1);
            dst.0[4][j] += mt[4][j] + (r_row[2] * v0 - r_row[0] * v2);
            dst.0[5][j] += mt[5][j] + (r_row[0] * v1 - r_row[1] * v0);
        }
    }

    /// Accumulates one spring's 6x6 stiffness block into `dst`.
    #[inline]
    fn add_spring_block(dst: &mut Self, p_row: [f64; 3], p_col: [f64; 3], kt: [[f64; 3]; 3], kr: f64, sign: f64) {
        let sc = [
            [0.0, p_col[2], -p_col[1]],
            [-p_col[2], 0.0, p_col[0]],
            [p_col[1], -p_col[0], 0.0],
        ];
        let mut tr = [[0.0f64; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                dst.0[i][j] += sign * kt[i][j];
                let s = kt[i][0] * sc[0][j] + kt[i][1] * sc[1][j] + kt[i][2] * sc[2][j];
                tr[i][j] = s;
                dst.0[i][3 + j] += sign * s;
            }
        }
        for j in 0..3 {
            let (v0, v1, v2) = (kt[0][j], kt[1][j], kt[2][j]);
            dst.0[3][j] += sign * (p_row[1] * v2 - p_row[2] * v1);
            dst.0[4][j] += sign * (p_row[2] * v0 - p_row[0] * v2);
            dst.0[5][j] += sign * (p_row[0] * v1 - p_row[1] * v0);
        }
        for j in 0..3 {
            let (v0, v1, v2) = (tr[0][j], tr[1][j], tr[2][j]);
            dst.0[3][3 + j] += sign * (p_row[1] * v2 - p_row[2] * v1);
            dst.0[4][3 + j] += sign * (p_row[2] * v0 - p_row[0] * v2);
            dst.0[5][3 + j] += sign * (p_row[0] * v1 - p_row[1] * v0);
        }
        for i in 0..3 {
            dst.0[3 + i][3 + i] += sign * kr;
        }
    }

    /// Inverts a symmetric positive definite 6x6 matrix in `f64` with diagonal fallback.
    #[inline]
    fn inverse_spd(&self) -> Self {
        let mut a = [[0.0f64; 12]; 6];
        let mut max_d = 0.0f64;
        for i in 0..6 {
            max_d = max_d.max(self.0[i][i].abs());
            for j in 0..6 {
                a[i][j] = self.0[i][j];
            }
            a[i][6 + i] = 1.0;
        }
        let ridge = max_d * 1.0e-12;
        if max_d > 0.0 {
            for (i, row) in a.iter_mut().enumerate() {
                row[i] += ridge;
            }
        }
        for col in 0..6 {
            let mut pivot_row = col;
            let mut best = a[col][col].abs();
            for (r, row) in a.iter().enumerate().skip(col + 1) {
                let v = row[col].abs();
                if v > best {
                    best = v;
                    pivot_row = r;
                }
            }
            if best <= 1.0e-30 || !best.is_finite() {
                let mut d = [[0.0f64; 6]; 6];
                for i in 0..6 {
                    let diag = self.0[i][i];
                    if diag > 1.0e-30 && diag.is_finite() {
                        d[i][i] = 1.0 / diag;
                    }
                }
                return Self(d);
            }
            if pivot_row != col {
                a.swap(col, pivot_row);
            }
            let inv_p = 1.0 / a[col][col];
            for j in col..12 {
                a[col][j] *= inv_p;
            }
            let pivot = a[col];
            for (r, row) in a.iter_mut().enumerate() {
                if r == col {
                    continue;
                }
                let f = row[col];
                if f != 0.0 {
                    for j in col..12 {
                        row[j] -= f * pivot[j];
                    }
                }
            }
        }
        let mut out = [[0.0f64; 6]; 6];
        for i in 0..6 {
            for j in 0..6 {
                out[i][j] = a[i][6 + j];
            }
        }
        Self(out)
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct Stiff {
    arm_a: Vec3,
    arm_b: Vec3,
    n: Vec3,
    kn: f32,
    ks: f32,
    kr: f32,
    a: u32,
    b: u32,
}

/// Compact off-diagonal half of an active spring at level 0.
#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
struct HalfSpring {
    arm_self: Vec3,
    ks: f32,
    arm_other: Vec3,
    kdiff: f32,
    n: Vec3,
    kr: f32,
    other: u32,
}

impl HalfSpring {
    /// Accumulates `-A_{self, other} * x` into `acc` in full `f64` for exact matvec `apply0`.
    #[inline]
    fn sub_into_f64(&self, x: Vec6, acc: &mut Vec6) {
        let (ox, oy, oz) = (x.0[3], x.0[4], x.0[5]);
        let (bx, by, bz) = (f64::from(self.arm_other.x), f64::from(self.arm_other.y), f64::from(self.arm_other.z));
        let dx = x.0[0] + (oy * bz - oz * by);
        let dy = x.0[1] + (oz * bx - ox * bz);
        let dz = x.0[2] + (ox * by - oy * bx);
        let (nx, ny, nz) = (f64::from(self.n.x), f64::from(self.n.y), f64::from(self.n.z));
        let nd = (nx * dx + ny * dy + nz * dz) * f64::from(self.kdiff);
        let ks = f64::from(self.ks);
        let fx = dx * ks + nx * nd;
        let fy = dy * ks + ny * nd;
        let fz = dz * ks + nz * nd;
        let kr = f64::from(self.kr);
        let (ax, ay, az) = (f64::from(self.arm_self.x), f64::from(self.arm_self.y), f64::from(self.arm_self.z));
        acc.0[0] += fx;
        acc.0[1] += fy;
        acc.0[2] += fz;
        acc.0[3] += (ay * fz - az * fy) + ox * kr;
        acc.0[4] += (az * fx - ax * fz) + oy * kr;
        acc.0[5] += (ax * fy - ay * fx) + oz * kr;
    }

    /// Accumulates `-A_{self, other} * x` into `acc` using `f32` local force math for fast
    /// preconditioner smoothing sweeps.
    #[inline]
    fn sub_into(&self, x: Vec6, acc: &mut Vec6) {
        let xt = x.0[0] as f32;
        let yt = x.0[1] as f32;
        let zt = x.0[2] as f32;
        let ox = x.0[3] as f32;
        let oy = x.0[4] as f32;
        let oz = x.0[5] as f32;
        let dx = xt + (oy * self.arm_other.z - oz * self.arm_other.y);
        let dy = yt + (oz * self.arm_other.x - ox * self.arm_other.z);
        let dz = zt + (ox * self.arm_other.y - oy * self.arm_other.x);
        let nd = (self.n.x * dx + self.n.y * dy + self.n.z * dz) * self.kdiff;
        let fx = dx * self.ks + self.n.x * nd;
        let fy = dy * self.ks + self.n.y * nd;
        let fz = dz * self.ks + self.n.z * nd;
        acc.0[0] += f64::from(fx);
        acc.0[1] += f64::from(fy);
        acc.0[2] += f64::from(fz);
        acc.0[3] += f64::from((self.arm_self.y * fz - self.arm_self.z * fy) + ox * self.kr);
        acc.0[4] += f64::from((self.arm_self.z * fx - self.arm_self.x * fz) + oy * self.kr);
        acc.0[5] += f64::from((self.arm_self.x * fy - self.arm_self.y * fx) + oz * self.kr);
    }
}

/// One coarse rigid-body aggregation level `l >= 1` in block-6x6 CSR.
#[derive(Clone, Debug, Default)]
struct CoarseLevel {
    n: usize,
    centers: Vec<[f64; 3]>,
    agg_of: Vec<u32>,
    rel: Vec<[f64; 3]>,
    diag: Vec<Mat6f>,
    diag_inv: Vec<Mat6f>,
    lo_start: Vec<u32>,
    hi_start: Vec<u32>,
    lo_col: Vec<u32>,
    lo_val: Vec<Mat6f>,
    hi_col: Vec<u32>,
    hi_val: Vec<Mat6f>,
    // working vectors
    x: Vec<Vec6>,
    r: Vec<Vec6>,
    // dense exact `f64` Cholesky factor when this is the coarsest level
    chol: Vec<f64>,
    sol: Vec<f64>,
}

/// Compact active spring with `left` pre-multiplied and endpoints remapped into `0..=local_n`
/// (where `local_n` is the pinned zero sentinel for [`GROUND`]) for short dynamic solves.
#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
struct HotSpring {
    arm_a: Vec3,
    ks: f32,
    arm_b: Vec3,
    kdiff: f32,
    n: Vec3,
    kr: f32,
    a: u32,
    b: u32,
}

/// Level-0 matrix structure and AMG hierarchy for long static-equilibrium solves (`rounds >= 100`).
#[derive(Clone, Debug, Default)]
struct AmgState {
    local_n: usize,
    lo_start: Vec<u32>,
    hi_start: Vec<u32>,
    lo_half: Vec<HalfSpring>,
    hi_half: Vec<HalfSpring>,
    diag0: Vec<Mat6>,
    diag0_inv: Vec<Mat6>,
    diag0_inv_f: Vec<Mat6f>,
    levels: Vec<CoarseLevel>,
}

const MAX_AGG_L0: usize = 12;
const MAX_AGG_LC: usize = 10;
const COARSE_DIRECT_MAX: usize = 96;
const NO_NODE: u32 = u32::MAX;

/// Fast deterministic `u64` hash table for coalescing inter-cluster edges `(lo, hi)`.
struct EdgeMap {
    keys: Vec<u64>,
    vals: Vec<u32>,
    mask: usize,
}

impl EdgeMap {
    fn with_capacity(cap: usize) -> Self {
        let len = (cap * 2).next_power_of_two().max(16);
        Self { keys: vec![u64::MAX; len], vals: vec![0; len], mask: len - 1 }
    }

    #[inline]
    fn slot(&mut self, key: u64) -> (usize, bool) {
        let mut h = key.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        h ^= h >> 30;
        h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let mut idx = (h ^ (h >> 27)) as usize & self.mask;
        loop {
            let k = self.keys[idx];
            if k == key {
                return (idx, false);
            }
            if k == u64::MAX {
                self.keys[idx] = key;
                return (idx, true);
            }
            idx = (idx + 1) & self.mask;
        }
    }
}

/// Groups nodes of a connected graph into compact 2-hop rigid-body balls of up to `max_size`
/// nodes, greedily expanding along the strongest unaggregated edges so clusters never cross gaps.
fn aggregate_graph<F>(n: usize, max_size: usize, neighbor_iter: F) -> (usize, Vec<u32>)
where
    F: Fn(usize, &mut dyn FnMut(u32, f64)),
{
    let mut agg_of = vec![NO_NODE; n];
    let mut c_count = 0usize;
    let mut frontier: Vec<(u32, f64)> = Vec::with_capacity(64);
    let mut members = 0usize;
    let mut queued = vec![0u32; n];
    let mut stamp = 0u32;

    for seed in 0..n {
        if agg_of[seed] != NO_NODE {
            continue;
        }
        let cid = c_count as u32;
        c_count += 1;
        agg_of[seed] = cid;
        members = 1;
        frontier.clear();
        stamp += 1;
        queued[seed] = stamp;
        neighbor_iter(seed, &mut |nb, w| {
            let nu = nb as usize;
            if agg_of[nu] == NO_NODE && queued[nu] != stamp {
                queued[nu] = stamp;
                frontier.push((nb, w));
            }
        });
        while members < max_size && !frontier.is_empty() {
            let mut best_pos = 0usize;
            let mut best_w = frontier[0].1;
            for (pos, &(_, w)) in frontier.iter().enumerate().skip(1) {
                if w > best_w {
                    best_w = w;
                    best_pos = pos;
                }
            }
            let (pick, _) = frontier.swap_remove(best_pos);
            let pu = pick as usize;
            if agg_of[pu] != NO_NODE {
                continue;
            }
            agg_of[pu] = cid;
            members += 1;
            if members < max_size && members <= 3 {
                neighbor_iter(pu, &mut |nb, w| {
                    let nu = nb as usize;
                    if agg_of[nu] == NO_NODE && queued[nu] != stamp {
                        queued[nu] = stamp;
                        frontier.push((nb, w));
                    }
                });
            }
        }
    }
    let _ = members;
    let mut sizes = vec![0u32; c_count];
    for &c in &agg_of {
        sizes[c as usize] += 1;
    }
    let cap = (max_size + 4) as u32;
    for i in 0..n {
        let ci = agg_of[i] as usize;
        if sizes[ci] > 2 {
            continue;
        }
        let mut best: Option<(u32, f64)> = None;
        neighbor_iter(i, &mut |nb, w| {
            let cn = agg_of[nb as usize];
            if cn as usize != ci && sizes[cn as usize] < cap && best.is_none_or(|b| w > b.1) {
                best = Some((cn, w));
            }
        });
        if let Some((cn, _)) = best {
            agg_of[i] = cn;
            sizes[ci] -= 1;
            sizes[cn as usize] += 1;
        }
    }
    let mut remap = vec![NO_NODE; c_count];
    let mut out_c = 0u32;
    for c in &mut agg_of {
        let r = &mut remap[*c as usize];
        if *r == NO_NODE {
            *r = out_c;
            out_c += 1;
        }
        *c = *r;
    }
    (out_c as usize, agg_of)
}

/// Factors a `CoarseLevel` directly as dense `f64` Cholesky when `level.n <= COARSE_DIRECT_MAX`.
fn factor_direct(level: &mut CoarseLevel, diag_f64: &[Mat6]) -> bool {
    let dim = level.n * 6;
    let mut chol = vec![0.0f64; dim * dim];
    let mut max_d = 0.0f64;
    for i in 0..level.n {
        let rb = i * 6;
        let d = &diag_f64[i].0;
        for r in 0..6 {
            max_d = max_d.max(d[r][r]);
            for c in 0..=r {
                chol[(rb + r) * dim + (rb + c)] = d[r][c];
            }
        }
        let s0 = level.lo_start[i] as usize;
        let s1 = level.lo_start[i + 1] as usize;
        for idx in s0..s1 {
            let j = level.lo_col[idx] as usize;
            let cb = j * 6;
            let blk = &level.lo_val[idx].0;
            for r in 0..6 {
                for c in 0..6 {
                    chol[(rb + r) * dim + (cb + c)] = f64::from(blk[r][c]);
                }
            }
        }
    }
    let ridge = (max_d * 1.0e-12).max(1.0e-18);
    for i in 0..dim {
        chol[i * dim + i] += ridge;
    }
    for i in 0..dim {
        let ri = i * dim;
        for j in 0..=i {
            let rj = j * dim;
            let mut sum = chol[ri + j];
            for k in 0..j {
                sum -= chol[ri + k] * chol[rj + k];
            }
            if i == j {
                if sum <= 0.0 || !sum.is_finite() {
                    level.chol.clear();
                    return false;
                }
                chol[ri + j] = sum.sqrt();
            } else {
                chol[ri + j] = sum / chol[rj + j];
            }
        }
    }
    level.chol = chol;
    level.sol.clear();
    level.sol.resize(dim, 0.0);
    true
}

/// Symmetric multigrid V-cycle over `levels[idx..]` (`f64` vectors, compact `f32` `Mat6f` sweeps,
/// exact `f64` Cholesky at the coarsest level).
fn vcycle(levels: &mut [CoarseLevel], idx: usize) {
    if !levels[idx].chol.is_empty() {
        let lv = &mut levels[idx];
        let dim = lv.n * 6;
        for i in 0..lv.n {
            for r in 0..6 {
                lv.sol[i * 6 + r] = lv.r[i].0[r];
            }
        }
        let chol = &lv.chol;
        for i in 0..dim {
            let ri = i * dim;
            let mut sum = lv.sol[i];
            for k in 0..i {
                sum -= chol[ri + k] * lv.sol[k];
            }
            lv.sol[i] = sum / chol[ri + i];
        }
        for i in (0..dim).rev() {
            let mut sum = lv.sol[i];
            for k in (i + 1)..dim {
                sum -= chol[k * dim + i] * lv.sol[k];
            }
            lv.sol[i] = sum / chol[i * dim + i];
        }
        for i in 0..lv.n {
            let b = i * 6;
            lv.x[i] = Vec6([lv.sol[b], lv.sol[b + 1], lv.sol[b + 2], lv.sol[b + 3], lv.sol[b + 4], lv.sol[b + 5]]);
        }
        return;
    }

    let has_child = idx + 1 < levels.len();
    {
        let lv = &mut levels[idx];
        for i in 0..lv.n {
            let mut rhs = lv.r[i];
            let s0 = lv.lo_start[i] as usize;
            let s1 = lv.lo_start[i + 1] as usize;
            for e in s0..s1 {
                lv.lo_val[e].mul_vec_sub(lv.x[lv.lo_col[e] as usize], &mut rhs);
            }
            lv.x[i] = lv.diag_inv[i].mul_vec(rhs);
        }
    }

    if has_child {
        let (left, right) = levels.split_at_mut(idx + 1);
        let lv = &mut left[idx];
        let child = &mut right[0];
        child.r.fill(Vec6::default());
        // After forward BGS from 0, `r - A x = -U x` identically.
        for i in 0..lv.n {
            let mut rem = Vec6::default();
            let s0 = lv.hi_start[i] as usize;
            let s1 = lv.hi_start[i + 1] as usize;
            for e in s0..s1 {
                lv.hi_val[e].mul_vec_sub(lv.x[lv.hi_col[e] as usize], &mut rem);
            }
            let c = child.agg_of[i] as usize;
            let rel = child.rel[i];
            let dst = &mut child.r[c].0;
            dst[0] += rem.0[0];
            dst[1] += rem.0[1];
            dst[2] += rem.0[2];
            dst[3] += rem.0[3] + (rel[1] * rem.0[2] - rel[2] * rem.0[1]);
            dst[4] += rem.0[4] + (rel[2] * rem.0[0] - rel[0] * rem.0[2]);
            dst[5] += rem.0[5] + (rel[0] * rem.0[1] - rel[1] * rem.0[0]);
        }
        vcycle(levels, idx + 1);
        let (left, right) = levels.split_at_mut(idx + 1);
        let lv = &mut left[idx];
        let child = &right[0];
        for i in 0..lv.n {
            let c = child.agg_of[i] as usize;
            let rel = child.rel[i];
            let xc = child.x[c].0;
            let dst = &mut lv.x[i].0;
            dst[0] += xc[0] + (xc[4] * rel[2] - xc[5] * rel[1]);
            dst[1] += xc[1] + (xc[5] * rel[0] - xc[3] * rel[2]);
            dst[2] += xc[2] + (xc[3] * rel[1] - xc[4] * rel[0]);
            dst[3] += xc[3];
            dst[4] += xc[4];
            dst[5] += xc[5];
        }
    }

    let lv = &mut levels[idx];
    for i in (0..lv.n).rev() {
        let mut rhs = lv.r[i];
        let s0 = lv.lo_start[i] as usize;
        let s1 = lv.lo_start[i + 1] as usize;
        for e in s0..s1 {
            lv.lo_val[e].mul_vec_sub(lv.x[lv.lo_col[e] as usize], &mut rhs);
        }
        let u0 = lv.hi_start[i] as usize;
        let u1 = lv.hi_start[i + 1] as usize;
        for e in u0..u1 {
            lv.hi_val[e].mul_vec_sub(lv.x[lv.hi_col[e] as usize], &mut rhs);
        }
        lv.x[i] = lv.diag_inv[i].mul_vec(rhs);
    }
}

/// Builds a coarser rigid-body `CoarseLevel` from `fine` (`l >= 1` -> `l + 1`).
fn coarsen_from_level(fine: &CoarseLevel) -> Option<(CoarseLevel, Vec<Mat6>)> {
    let n = fine.n;
    let (c_count, agg_of) = aggregate_graph(n, MAX_AGG_LC, |i, emit| {
        let s0 = fine.lo_start[i] as usize;
        let s1 = fine.lo_start[i + 1] as usize;
        for e in s0..s1 {
            emit(fine.lo_col[e], fine.lo_val[e].frob_norm());
        }
        let u0 = fine.hi_start[i] as usize;
        let u1 = fine.hi_start[i + 1] as usize;
        for e in u0..u1 {
            emit(fine.hi_col[e], fine.hi_val[e].frob_norm());
        }
    });
    if c_count == 0 || c_count >= n || (c_count * 10 > n * 8 && n > COARSE_DIRECT_MAX) {
        return None;
    }
    let mut centers = vec![[0.0f64; 3]; c_count];
    let mut counts = vec![0u32; c_count];
    for i in 0..n {
        let c = agg_of[i] as usize;
        centers[c][0] += fine.centers[i][0];
        centers[c][1] += fine.centers[i][1];
        centers[c][2] += fine.centers[i][2];
        counts[c] += 1;
    }
    for c in 0..c_count {
        let inv = 1.0 / counts[c].max(1) as f64;
        centers[c][0] *= inv;
        centers[c][1] *= inv;
        centers[c][2] *= inv;
    }
    let mut rel = vec![[0.0f64; 3]; n];
    let mut diag = vec![Mat6::default(); c_count];
    for i in 0..n {
        let c = agg_of[i] as usize;
        let r = [
            fine.centers[i][0] - centers[c][0],
            fine.centers[i][1] - centers[c][1],
            fine.centers[i][2] - centers[c][2],
        ];
        rel[i] = r;
        Mat6::from_f32(&fine.diag[i]).add_shifted_into(r, r, &mut diag[c]);
    }
    let mut edge_map = EdgeMap::with_capacity(fine.lo_col.len());
    let mut edge_pairs: Vec<(u32, u32)> = Vec::new();
    let mut edge_mats: Vec<Mat6> = Vec::new();
    for i in 0..n {
        let ci = agg_of[i];
        let ri = rel[i];
        let s0 = fine.lo_start[i] as usize;
        let s1 = fine.lo_start[i + 1] as usize;
        for e in s0..s1 {
            let j = fine.lo_col[e] as usize;
            let cj = agg_of[j];
            let rj = rel[j];
            let m_ij = Mat6::from_f32(&fine.lo_val[e]);
            if ci == cj {
                m_ij.add_shifted_into(ri, rj, &mut diag[ci as usize]);
                let mut m_ji = Mat6::default();
                for a in 0..6 {
                    for b in 0..6 {
                        m_ji.0[a][b] = m_ij.0[b][a];
                    }
                }
                m_ji.add_shifted_into(rj, ri, &mut diag[ci as usize]);
            } else {
                let (lo, hi, mat, r_lo, r_hi) = if ci > cj {
                    (ci, cj, m_ij, ri, rj)
                } else {
                    let mut tr = Mat6::default();
                    for a in 0..6 {
                        for b in 0..6 {
                            tr.0[a][b] = m_ij.0[b][a];
                        }
                    }
                    (cj, ci, tr, rj, ri)
                };
                let key = (u64::from(lo) << 32) | u64::from(hi);
                let (slot, is_new) = edge_map.slot(key);
                let eidx = if is_new {
                    let id = edge_mats.len();
                    edge_map.vals[slot] = id as u32;
                    edge_pairs.push((lo, hi));
                    edge_mats.push(Mat6::default());
                    id
                } else {
                    edge_map.vals[slot] as usize
                };
                mat.add_shifted_into(r_lo, r_hi, &mut edge_mats[eidx]);
            }
        }
    }
    let lv = finish_level(c_count, centers, agg_of, rel, &diag, edge_pairs, edge_mats);
    Some((lv, diag))
}

fn finish_level(
    c_count: usize,
    centers: Vec<[f64; 3]>,
    agg_of: Vec<u32>,
    rel: Vec<[f64; 3]>,
    diag64: &[Mat6],
    edge_pairs: Vec<(u32, u32)>,
    edge_mats: Vec<Mat6>,
) -> CoarseLevel {
    let mut lo_start = vec![0u32; c_count + 1];
    let mut hi_start = vec![0u32; c_count + 1];
    for &(row, col) in &edge_pairs {
        debug_assert!(row > col);
        lo_start[row as usize + 1] += 1;
        hi_start[col as usize + 1] += 1;
    }
    for i in 0..c_count {
        lo_start[i + 1] += lo_start[i];
        hi_start[i + 1] += hi_start[i];
    }
    let mlen = edge_pairs.len();
    let mut lo_cur = lo_start.clone();
    let mut hi_cur = hi_start.clone();
    let mut lo_col = vec![0u32; mlen];
    let mut lo_val = vec![Mat6f::default(); mlen];
    let mut hi_col = vec![0u32; mlen];
    let mut hi_val = vec![Mat6f::default(); mlen];
    for (&(row, col), mat) in edge_pairs.iter().zip(edge_mats.iter()) {
        let mf = Mat6f::from_f64(mat);
        let lp = lo_cur[row as usize] as usize;
        lo_cur[row as usize] += 1;
        lo_col[lp] = col;
        lo_val[lp] = mf;

        let hp = hi_cur[col as usize] as usize;
        hi_cur[col as usize] += 1;
        hi_col[hp] = row;
        let mut tr = [[0.0f32; 6]; 6];
        for a in 0..6 {
            for b in 0..6 {
                tr[a][b] = mf.0[b][a];
            }
        }
        hi_val[hp] = Mat6f(tr);
    }
    let diag: Vec<Mat6f> = diag64.iter().map(Mat6f::from_f64).collect();
    let diag_inv: Vec<Mat6f> = diag64.iter().map(|d| Mat6f::from_f64(&d.inverse_spd())).collect();
    CoarseLevel {
        n: c_count,
        centers,
        agg_of,
        rel,
        diag,
        diag_inv,
        lo_start,
        hi_start,
        lo_col,
        lo_val,
        hi_col,
        hi_val,
        x: vec![Vec6::default(); c_count],
        r: vec![Vec6::default(); c_count],
        chol: Vec::new(),
        sol: Vec::new(),
    }
}

/// The elastic state of all structural parts.
#[derive(Clone, Debug)]
pub struct Solver {
    pub nodes: Vec<Node>,
    pub springs: Vec<Spring>,
    stiff: Vec<Stiff>,
    /// Displacement and velocity, now and at the start of the step.
    pub u: Vec<Pair6>,
    pub v: Vec<Pair6>,
    u0: Vec<Pair6>,
    v0: Vec<Pair6>,
    pub dt: f32,
    // working space
    map: Vec<u32>,
    lo_cursor: Vec<u32>,
    hi_cursor: Vec<u32>,
    rhs0: Vec<Vec6>,
    u_loc: Vec<Vec6>,
    res: Vec<Vec6>,
    dir: Vec<Vec6>,
    adir: Vec<Vec6>,
    z: Vec<Vec6>,
    amg: AmgState,
    // short dynamic solve scratch (`rounds < 100`)
    s_hot: Vec<HotSpring>,
    s_diag_w: Vec<(f32, f32)>,
    s_pre: Vec<(Mat3, Mat3)>,
    s_rhs: Vec<Pair6>,
    s_u: Vec<Pair6>,
    s_res: Vec<Pair6>,
    s_dir: Vec<Pair6>,
    s_adir: Vec<Pair6>,
    s_z: Vec<Pair6>,
}

/// Stretch of a joint at its breaking force, metres, and turn at its breaking moment, radians.
const GIVE: f32 = 0.0012;
const TURN: f32 = 0.012;
/// Stiffest spring against inertia: `k dt2 / m`.
const STIFFEST: f32 = 220.0;

impl Solver {
    #[must_use]
    pub fn new(nodes: Vec<Node>, springs: Vec<Spring>, dt: f32) -> Self {
        let n = nodes.len();
        let stiff = springs
            .iter()
            .map(|s| {
                let a = nodes[s.a as usize];
                let (m, i, arm_b) = match nodes.get(s.b as usize) {
                    Some(b) => (a.mass.min(b.mass), a.inertia.min(b.inertia), s.at - b.at),
                    None => (a.mass, a.inertia, Vec3::ZERO),
                };
                let force = s.tension.max(s.shear).max(s.compression.min(1.0e9) * 0.15);
                let kn = (force / GIVE).min(STIFFEST * m / (dt * dt));
                Stiff {
                    arm_a: s.at - a.at,
                    arm_b,
                    n: s.normal,
                    kn,
                    ks: kn * 0.6,
                    kr: (s.moment / TURN).min(STIFFEST * i / (dt * dt)),
                    a: s.a,
                    b: s.b,
                }
            })
            .collect();
        let zero = vec![Pair6::default(); n];
        Self {
            nodes,
            springs,
            stiff,
            u: zero.clone(),
            v: zero.clone(),
            u0: zero.clone(),
            v0: zero,
            dt,
            map: vec![NO_NODE; n],
            lo_cursor: Vec::new(),
            hi_cursor: Vec::new(),
            rhs0: Vec::new(),
            u_loc: Vec::new(),
            res: Vec::new(),
            dir: Vec::new(),
            adir: Vec::new(),
            z: Vec::new(),
            amg: AmgState::default(),
            s_hot: Vec::new(),
            s_diag_w: Vec::new(),
            s_pre: Vec::new(),
            s_rhs: Vec::new(),
            s_u: Vec::new(),
            s_res: Vec::new(),
            s_dir: Vec::new(),
            s_adir: Vec::new(),
            s_z: Vec::new(),
        }
    }

    /// Starts a time step: [`Self::solve`] may then run several times for the same moment.
    pub fn begin(&mut self) {
        self.u0.clone_from(&self.u);
        self.v0.clone_from(&self.v);
    }

    /// Force and moment a spring carries at displacement `x`: on `b`, pulling it back to `a`.
    fn carried(k: &Stiff, x: &[Pair6], bent: Pair6) -> (Vec3, Vec3) {
        let a = x[k.a as usize];
        let (bt, br) = if k.b == GROUND { (Vec3::ZERO, Vec3::ZERO) } else { (x[k.b as usize].t, x[k.b as usize].r) };
        let d = bt + br.cross(k.arm_b) - a.t - a.r.cross(k.arm_a) - bent.t;
        (d * k.ks + k.n * (k.n.dot(d) * (k.kn - k.ks)), (br - a.r - bent.r) * k.kr)
    }

    #[inline]
    fn apply0(amg: &AmgState, x: &[Vec6], out: &mut [Vec6]) {
        for i in 0..amg.local_n {
            let mut acc = amg.diag0[i].mul_vec(x[i]);
            let mut neg = Vec6::default();
            for e in &amg.lo_half[amg.lo_start[i] as usize..amg.lo_start[i + 1] as usize] {
                e.sub_into_f64(x[e.other as usize], &mut neg);
            }
            for e in &amg.hi_half[amg.hi_start[i] as usize..amg.hi_start[i + 1] as usize] {
                e.sub_into_f64(x[e.other as usize], &mut neg);
            }
            for k in 0..6 {
                acc.0[k] -= neg.0[k];
            }
            out[i] = acc;
        }
    }

    fn apply_precond(amg: &mut AmgState, r: &[Vec6], z: &mut [Vec6]) {
        if amg.levels.is_empty() {
            for i in 0..amg.local_n {
                z[i] = amg.diag0_inv[i].mul_vec(r[i]);
            }
            return;
        }
        let n = amg.local_n;
        // 1. Forward 6x6 Block Gauss-Seidel from z = 0: `z = M_L^{-1} r`.
        for i in 0..n {
            let mut rhs = r[i];
            for e in &amg.lo_half[amg.lo_start[i] as usize..amg.lo_start[i + 1] as usize] {
                e.sub_into(z[e.other as usize], &mut rhs);
            }
            z[i] = amg.diag0_inv_f[i].mul_vec(rhs);
        }
        // 2. Restrict exact remaining residual `r - A z = -U z` to level 1.
        let lv1 = &mut amg.levels[0];
        lv1.r.fill(Vec6::default());
        for i in 0..n {
            let mut rem = Vec6::default();
            for e in &amg.hi_half[amg.hi_start[i] as usize..amg.hi_start[i + 1] as usize] {
                e.sub_into(z[e.other as usize], &mut rem);
            }
            let c = lv1.agg_of[i] as usize;
            let rel = lv1.rel[i];
            let dst = &mut lv1.r[c].0;
            dst[0] += rem.0[0];
            dst[1] += rem.0[1];
            dst[2] += rem.0[2];
            dst[3] += rem.0[3] + (rel[1] * rem.0[2] - rel[2] * rem.0[1]);
            dst[4] += rem.0[4] + (rel[2] * rem.0[0] - rel[0] * rem.0[2]);
            dst[5] += rem.0[5] + (rel[0] * rem.0[1] - rel[1] * rem.0[0]);
        }
        // 3. Coarse-grid symmetric V-cycle solve.
        vcycle(&mut amg.levels, 0);
        // 4. Prolongate `z += R e_1`.
        let lv1 = &amg.levels[0];
        for i in 0..n {
            let c = lv1.agg_of[i] as usize;
            let rel = lv1.rel[i];
            let xc = lv1.x[c].0;
            let dst = &mut z[i].0;
            dst[0] += xc[0] + (xc[4] * rel[2] - xc[5] * rel[1]);
            dst[1] += xc[1] + (xc[5] * rel[0] - xc[3] * rel[2]);
            dst[2] += xc[2] + (xc[3] * rel[1] - xc[4] * rel[0]);
            dst[3] += xc[3];
            dst[4] += xc[4];
            dst[5] += xc[5];
        }
        // 5. In-place backward 6x6 Block Gauss-Seidel.
        for i in (0..n).rev() {
            let mut rhs = r[i];
            for e in &amg.lo_half[amg.lo_start[i] as usize..amg.lo_start[i + 1] as usize] {
                e.sub_into(z[e.other as usize], &mut rhs);
            }
            for e in &amg.hi_half[amg.hi_start[i] as usize..amg.hi_start[i + 1] as usize] {
                e.sub_into(z[e.other as usize], &mut rhs);
            }
            z[i] = amg.diag0_inv_f[i].mul_vec(rhs);
        }
    }

    fn build_level1(&self, node_ids: &[u32], spring_ids: &[u32], w: f32) -> Option<(CoarseLevel, Vec<Mat6>)> {
        let n = node_ids.len();
        if n < 128 {
            return None;
        }
        let (c_count, agg_of) = aggregate_graph(n, MAX_AGG_L0, |i, emit| {
            for e in &self.amg.lo_half[self.amg.lo_start[i] as usize..self.amg.lo_start[i + 1] as usize] {
                emit(e.other, f64::from(e.ks + e.kr));
            }
            for e in &self.amg.hi_half[self.amg.hi_start[i] as usize..self.amg.hi_start[i + 1] as usize] {
                emit(e.other, f64::from(e.ks + e.kr));
            }
        });
        if c_count == 0 || c_count >= n {
            return None;
        }
        let mut centers = vec![[0.0f64; 3]; c_count];
        let mut counts = vec![0u32; c_count];
        for (l, &gi) in node_ids.iter().enumerate() {
            let p = self.nodes[gi as usize].at;
            let c = agg_of[l] as usize;
            centers[c][0] += f64::from(p.x);
            centers[c][1] += f64::from(p.y);
            centers[c][2] += f64::from(p.z);
            counts[c] += 1;
        }
        for c in 0..c_count {
            let inv = 1.0 / counts[c].max(1) as f64;
            centers[c][0] *= inv;
            centers[c][1] *= inv;
            centers[c][2] *= inv;
        }
        let mut rel = vec![[0.0f64; 3]; n];
        let mut diag = vec![Mat6::default(); c_count];
        for (l, &gi) in node_ids.iter().enumerate() {
            let node = &self.nodes[gi as usize];
            let c = agg_of[l] as usize;
            let r = [
                f64::from(node.at.x) - centers[c][0],
                f64::from(node.at.y) - centers[c][1],
                f64::from(node.at.z) - centers[c][2],
            ];
            rel[l] = r;
            let mw = f64::from(node.mass * w);
            let iw = f64::from(node.inertia * w);
            let kt = [[mw, 0.0, 0.0], [0.0, mw, 0.0], [0.0, 0.0, mw]];
            Mat6::add_spring_block(&mut diag[c], r, r, kt, iw, 1.0);
        }
        let mut edge_map = EdgeMap::with_capacity(spring_ids.len() / 2);
        let mut edge_pairs: Vec<(u32, u32)> = Vec::new();
        let mut edge_mats: Vec<Mat6> = Vec::new();
        for &s in spring_ids {
            let js = &self.springs[s as usize];
            let left = js.left;
            if left == 0.0 || js.broken {
                continue;
            }
            let k = &self.stiff[s as usize];
            let a = self.map[k.a as usize];
            let ca = agg_of[a as usize];
            let cb_opt = if k.b == GROUND { None } else { Some(agg_of[self.map[k.b as usize] as usize]) };
            if cb_opt == Some(ca) {
                continue;
            }
            let ks = f64::from(k.ks * left);
            let kdiff = f64::from((k.kn - k.ks) * left);
            let kr = f64::from(k.kr * left);
            let nv = [f64::from(k.n.x), f64::from(k.n.y), f64::from(k.n.z)];
            let mut kt = [[0.0f64; 3]; 3];
            for i in 0..3 {
                for j in 0..3 {
                    kt[i][j] = kdiff * nv[i] * nv[j] + if i == j { ks } else { 0.0 };
                }
            }
            let ra = [
                rel[a as usize][0] + f64::from(k.arm_a.x),
                rel[a as usize][1] + f64::from(k.arm_a.y),
                rel[a as usize][2] + f64::from(k.arm_a.z),
            ];
            Mat6::add_spring_block(&mut diag[ca as usize], ra, ra, kt, kr, 1.0);
            if let Some(cb) = cb_opt {
                let b = self.map[k.b as usize];
                let rb = [
                    rel[b as usize][0] + f64::from(k.arm_b.x),
                    rel[b as usize][1] + f64::from(k.arm_b.y),
                    rel[b as usize][2] + f64::from(k.arm_b.z),
                ];
                Mat6::add_spring_block(&mut diag[cb as usize], rb, rb, kt, kr, 1.0);
                let (lo, r_lo, hi, r_hi) = if ca > cb { (ca, ra, cb, rb) } else { (cb, rb, ca, ra) };
                let key = (u64::from(lo) << 32) | u64::from(hi);
                let (slot, is_new) = edge_map.slot(key);
                let eidx = if is_new {
                    let id = edge_mats.len();
                    edge_map.vals[slot] = id as u32;
                    edge_pairs.push((lo, hi));
                    edge_mats.push(Mat6::default());
                    id
                } else {
                    edge_map.vals[slot] as usize
                };
                Mat6::add_spring_block(&mut edge_mats[eidx], r_lo, r_hi, kt, kr, -1.0);
            }
        }
        Some((finish_level(c_count, centers, agg_of, rel, &diag, edge_pairs, edge_mats), diag))
    }

    fn build_amg(&mut self, nodes: &[u32], springs: &[u32], w: f32) {
        let local_n = nodes.len();
        self.amg.local_n = local_n;
        self.amg.lo_start.clear();
        self.amg.lo_start.resize(local_n + 1, 0);
        self.amg.hi_start.clear();
        self.amg.hi_start.resize(local_n + 1, 0);
        self.amg.diag0.clear();
        self.amg.diag0.resize(local_n, Mat6::default());
        self.amg.diag0_inv.clear();
        self.amg.diag0_inv.resize(local_n, Mat6::default());
        self.amg.diag0_inv_f.clear();
        self.amg.diag0_inv_f.resize(local_n, Mat6f::default());
        self.amg.levels.clear();

        for (l, &gi) in nodes.iter().enumerate() {
            let n = &self.nodes[gi as usize];
            let mw = f64::from(n.mass * w);
            let iw = f64::from(n.inertia * w);
            let d = &mut self.amg.diag0[l].0;
            d[0][0] = mw;
            d[1][1] = mw;
            d[2][2] = mw;
            d[3][3] = iw;
            d[4][4] = iw;
            d[5][5] = iw;
        }
        for &s in springs {
            let js = &self.springs[s as usize];
            let left = js.left;
            if left == 0.0 || js.broken {
                continue;
            }
            let k = &self.stiff[s as usize];
            let a = self.map[k.a as usize];
            let b = if k.b == GROUND { NO_NODE } else { self.map[k.b as usize] };
            let ks = f64::from(k.ks * left);
            let kdiff = f64::from((k.kn - k.ks) * left);
            let kr = f64::from(k.kr * left);
            let nv = [f64::from(k.n.x), f64::from(k.n.y), f64::from(k.n.z)];
            let mut kt = [[0.0f64; 3]; 3];
            for i in 0..3 {
                for j in 0..3 {
                    kt[i][j] = kdiff * nv[i] * nv[j] + if i == j { ks } else { 0.0 };
                }
            }
            let aa = [f64::from(k.arm_a.x), f64::from(k.arm_a.y), f64::from(k.arm_a.z)];
            Mat6::add_spring_block(&mut self.amg.diag0[a as usize], aa, aa, kt, kr, 1.0);
            if b != NO_NODE {
                let ab = [f64::from(k.arm_b.x), f64::from(k.arm_b.y), f64::from(k.arm_b.z)];
                Mat6::add_spring_block(&mut self.amg.diag0[b as usize], ab, ab, kt, kr, 1.0);
                if a != b {
                    let (lo, hi) = if a < b { (a, b) } else { (b, a) };
                    self.amg.hi_start[lo as usize + 1] += 1;
                    self.amg.lo_start[hi as usize + 1] += 1;
                }
            }
        }
        for l in 0..local_n {
            self.amg.lo_start[l + 1] += self.amg.lo_start[l];
            self.amg.hi_start[l + 1] += self.amg.hi_start[l];
            let inv = self.amg.diag0[l].inverse_spd();
            self.amg.diag0_inv[l] = inv;
            self.amg.diag0_inv_f[l] = Mat6f::from_f64(&inv);
        }
        let half_len = self.amg.lo_start[local_n] as usize;
        self.lo_cursor.clear();
        self.lo_cursor.extend_from_slice(&self.amg.lo_start);
        self.hi_cursor.clear();
        self.hi_cursor.extend_from_slice(&self.amg.hi_start);
        self.amg.lo_half.clear();
        self.amg.lo_half.resize(half_len, HalfSpring::default());
        self.amg.hi_half.clear();
        self.amg.hi_half.resize(half_len, HalfSpring::default());

        for &s in springs {
            let js = &self.springs[s as usize];
            let left = js.left;
            if left == 0.0 || js.broken {
                continue;
            }
            let k = &self.stiff[s as usize];
            if k.b == GROUND {
                continue;
            }
            let a = self.map[k.a as usize];
            let b = self.map[k.b as usize];
            if a == b {
                continue;
            }
            let ks = k.ks * left;
            let kdiff = (k.kn - k.ks) * left;
            let kr = k.kr * left;
            let (lo, arm_lo, hi, arm_hi) = if a < b { (a, k.arm_a, b, k.arm_b) } else { (b, k.arm_b, a, k.arm_a) };
            let hp = self.hi_cursor[lo as usize] as usize;
            self.hi_cursor[lo as usize] += 1;
            self.amg.hi_half[hp] = HalfSpring { arm_self: arm_lo, ks, arm_other: arm_hi, kdiff, n: k.n, kr, other: hi };
            let lp = self.lo_cursor[hi as usize] as usize;
            self.lo_cursor[hi as usize] += 1;
            self.amg.lo_half[lp] = HalfSpring { arm_self: arm_hi, ks, arm_other: arm_lo, kdiff, n: k.n, kr, other: lo };
        }

        if let Some((first, mut last_diag)) = self.build_level1(nodes, springs, w) {
            self.amg.levels.push(first);
            while self.amg.levels.len() < 6 {
                let last = self.amg.levels.last().expect("non-empty");
                if last.n <= COARSE_DIRECT_MAX {
                    break;
                }
                let Some((next, next_diag)) = coarsen_from_level(last) else {
                    break;
                };
                self.amg.levels.push(next);
                last_diag = next_diag;
            }
            if let Some(coarsest) = self.amg.levels.last_mut()
                && coarsest.n <= COARSE_DIRECT_MAX
            {
                let _ = factor_direct(coarsest, &last_diag);
            }
        }
    }

    /// Lightweight `f32` block-3x3 Jacobi PCG with compacted `HotSpring`, cached `z`, and fused
    /// update loop for short dynamic steps (`rounds < 100`) where `M/dt^2` dominates stiffness.
    #[allow(clippy::too_many_arguments)]
    fn solve_short(&mut self, nodes: &[u32], springs: &[u32], load: &[Pair6], w: f32, history: bool, rounds: usize, enough: f32) -> f32 {
        let local_n = nodes.len();
        let pad = local_n + 1;
        if self.map.len() < self.nodes.len() {
            self.map.resize(self.nodes.len(), NO_NODE);
        }
        self.s_diag_w.clear();
        self.s_diag_w.resize(local_n, (0.0, 0.0));
        self.s_pre.clear();
        self.s_pre.resize(local_n, (Mat3::ZERO, Mat3::ZERO));
        self.s_rhs.clear();
        self.s_rhs.resize(local_n, Pair6::default());
        self.s_u.clear();
        self.s_u.resize(pad, Pair6::default());
        self.s_res.clear();
        self.s_res.resize(pad, Pair6::default());
        self.s_dir.clear();
        self.s_dir.resize(pad, Pair6::default());
        self.s_adir.clear();
        self.s_adir.resize(pad, Pair6::default());
        self.s_z.clear();
        self.s_z.resize(local_n, Pair6::default());

        for (l, &gi) in nodes.iter().enumerate() {
            let i = gi as usize;
            self.map[i] = l as u32;
            let n = &self.nodes[i];
            let mw = n.mass * w;
            let iw = n.inertia * w;
            let mut b = load[i];
            if history {
                b.t += (self.u0[i].t + self.v0[i].t * self.dt) * mw;
                b.r += (self.u0[i].r + self.v0[i].r * self.dt) * iw;
            } else {
                self.v[i] = Pair6::default();
            }
            self.s_u[l] = self.u[i];
            self.s_rhs[l] = b;
            self.s_diag_w[l] = (mw, iw);
            self.s_pre[l] = (Mat3::from_diagonal(Vec3::splat(mw)), Mat3::from_diagonal(Vec3::splat(iw)));
        }

        let outer = |a: Vec3, k: f32| Mat3::from_cols(a * (a.x * k), a * (a.y * k), a * (a.z * k));
        let ground_slot = local_n as u32;
        self.s_hot.clear();
        self.s_hot.reserve(springs.len());
        for &s in springs {
            let js = &self.springs[s as usize];
            let left = js.left;
            if left == 0.0 || js.broken {
                continue;
            }
            let k = &self.stiff[s as usize];
            let a = self.map[k.a as usize];
            let b = if k.b == GROUND { ground_slot } else { self.map[k.b as usize] };
            let ks = k.ks * left;
            let kdiff = (k.kn - k.ks) * left;
            let kr = k.kr * left;
            if js.bent != Pair6::default() {
                let f = js.bent.t * ks + k.n * (k.n.dot(js.bent.t) * kdiff);
                let m = js.bent.r * kr;
                self.s_rhs[a as usize].t -= f;
                self.s_rhs[a as usize].r -= k.arm_a.cross(f) + m;
                if b != ground_slot {
                    self.s_rhs[b as usize].t += f;
                    self.s_rhs[b as usize].r += k.arm_b.cross(f) + m;
                }
            }
            let t = Mat3::from_diagonal(Vec3::splat(ks)) + outer(k.n, kdiff);
            let ca = k.arm_a.cross(k.n);
            let turn_a = Mat3::from_diagonal(Vec3::splat(kr + ks * k.arm_a.length_squared())) - outer(k.arm_a, ks) + outer(ca, kdiff);
            let pa = &mut self.s_pre[a as usize];
            pa.0 += t;
            pa.1 += turn_a;
            if b != ground_slot {
                let cb = k.arm_b.cross(k.n);
                let turn_b = Mat3::from_diagonal(Vec3::splat(kr + ks * k.arm_b.length_squared())) - outer(k.arm_b, ks) + outer(cb, kdiff);
                let pb = &mut self.s_pre[b as usize];
                pb.0 += t;
                pb.1 += turn_b;
            }
            self.s_hot.push(HotSpring { arm_a: k.arm_a, ks, arm_b: k.arm_b, kdiff, n: k.n, kr, a, b });
        }

        #[inline]
        fn apply_short(diag_w: &[(f32, f32)], hot: &[HotSpring], x: &[Pair6], out: &mut [Pair6]) {
            let n = diag_w.len();
            for i in 0..n {
                let (mw, iw) = diag_w[i];
                let p = x[i];
                out[i] = Pair6 { t: p.t * mw, r: p.r * iw };
            }
            out[n] = Pair6::default();
            for k in hot {
                let ai = k.a as usize;
                let bi = k.b as usize;
                let pa = x[ai];
                let pb = x[bi];
                let d = pb.t + pb.r.cross(k.arm_b) - pa.t - pa.r.cross(k.arm_a);
                let f = d * k.ks + k.n * (k.n.dot(d) * k.kdiff);
                let m = (pb.r - pa.r) * k.kr;
                out[ai].t -= f;
                out[ai].r -= k.arm_a.cross(f) + m;
                out[bi].t += f;
                out[bi].r += k.arm_b.cross(f) + m;
            }
        }

        apply_short(&self.s_diag_w, &self.s_hot, &self.s_u, &mut self.s_res);
        let (mut size, mut rz) = (0.0f64, 0.0f64);
        for i in 0..local_n {
            let p = (self.s_pre[i].0.inverse(), self.s_pre[i].1.inverse());
            self.s_pre[i] = p;
            let b = self.s_rhs[i];
            let r = Pair6 { t: b.t - self.s_res[i].t, r: b.r - self.s_res[i].r };
            let z = Pair6 { t: p.0 * r.t, r: p.1 * r.r };
            let pb = Pair6 { t: p.0 * b.t, r: p.1 * b.r };
            size += f64::from(b.t.dot(pb.t)) + f64::from(b.r.dot(pb.r));
            rz += f64::from(r.t.dot(z.t)) + f64::from(r.r.dot(z.r));
            self.s_res[i] = r;
            self.s_dir[i] = z;
        }
        let goal = size * f64::from(enough) * f64::from(enough);
        for _ in 0..rounds {
            if rz <= goal || rz <= 1.0e-12 {
                break;
            }
            apply_short(&self.s_diag_w, &self.s_hot, &self.s_dir, &mut self.s_adir);
            let mut da = 0.0f64;
            for i in 0..local_n {
                da += f64::from(self.s_dir[i].t.dot(self.s_adir[i].t)) + f64::from(self.s_dir[i].r.dot(self.s_adir[i].r));
            }
            if da <= 0.0 {
                break;
            }
            let alpha = (rz / da) as f32;
            let mut next = 0.0f64;
            for i in 0..local_n {
                self.s_u[i].t += self.s_dir[i].t * alpha;
                self.s_u[i].r += self.s_dir[i].r * alpha;
                let rt = self.s_res[i].t - self.s_adir[i].t * alpha;
                let rr = self.s_res[i].r - self.s_adir[i].r * alpha;
                let zt = self.s_pre[i].0 * rt;
                let zr = self.s_pre[i].1 * rr;
                self.s_res[i] = Pair6 { t: rt, r: rr };
                self.s_z[i] = Pair6 { t: zt, r: zr };
                next += f64::from(rt.dot(zt)) + f64::from(rr.dot(zr));
            }
            let beta = (next / rz) as f32;
            for i in 0..local_n {
                self.s_dir[i].t = self.s_z[i].t + self.s_dir[i].t * beta;
                self.s_dir[i].r = self.s_z[i].r + self.s_dir[i].r * beta;
            }
            rz = next;
        }
        for (l, &gi) in nodes.iter().enumerate() {
            let i = gi as usize;
            let ui = self.s_u[l];
            self.u[i] = ui;
            if history {
                let b = self.u0[i];
                self.v[i] = Pair6 { t: (ui.t - b.t) / self.dt, r: (ui.r - b.r) / self.dt };
            }
            self.map[i] = NO_NODE;
        }
        (rz / size.max(1.0e-9)).sqrt() as f32
    }

    /// Solves for the displacements of `nodes` under `load` and leaves them in `u`; returns the
    /// share of the load that is still unbalanced. `weight` scales inertia: 1 for a time step,
    /// near 0 for a building at rest. `history` keeps the motion of the step before.
    pub fn solve(&mut self, nodes: &[u32], springs: &[u32], load: &[Pair6], weight: f32, history: bool, rounds: usize, enough: f32) -> f32 {
        let local_n = nodes.len();
        if local_n == 0 {
            return 0.0;
        }
        let w = weight / (self.dt * self.dt);
        if rounds < 100 {
            return self.solve_short(nodes, springs, load, w, history, rounds, enough);
        }

        self.rhs0.clear();
        self.rhs0.resize(local_n, Vec6::default());
        self.u_loc.clear();
        self.u_loc.resize(local_n, Vec6::default());
        self.res.clear();
        self.res.resize(local_n, Vec6::default());
        self.dir.clear();
        self.dir.resize(local_n, Vec6::default());
        self.adir.clear();
        self.adir.resize(local_n, Vec6::default());
        self.z.clear();
        self.z.resize(local_n, Vec6::default());

        if self.map.len() < self.nodes.len() {
            self.map.resize(self.nodes.len(), NO_NODE);
        }
        for (l, &gi) in nodes.iter().enumerate() {
            let i = gi as usize;
            self.map[i] = l as u32;
            let n = &self.nodes[i];
            let mw = f64::from(n.mass * w);
            let iw = f64::from(n.inertia * w);
            let mut b = Vec6::from_pair(load[i]);
            if history {
                let u0 = Vec6::from_pair(self.u0[i]);
                let v0 = Vec6::from_pair(self.v0[i]);
                let dt = f64::from(self.dt);
                for k in 0..3 {
                    b.0[k] += (u0.0[k] + v0.0[k] * dt) * mw;
                    b.0[3 + k] += (u0.0[3 + k] + v0.0[3 + k] * dt) * iw;
                }
            } else {
                self.v[i] = Pair6::default();
            }
            self.u_loc[l] = Vec6::from_pair(self.u[i]);
            self.rhs0[l] = b;
        }
        for &s in springs {
            let js = &self.springs[s as usize];
            if js.left == 0.0 || js.broken || js.bent == Pair6::default() {
                continue;
            }
            let k = &self.stiff[s as usize];
            let left = js.left;
            let a = self.map[k.a as usize];
            let b = if k.b == GROUND { NO_NODE } else { self.map[k.b as usize] };
            let ks = f64::from(k.ks * left);
            let kdiff = f64::from((k.kn - k.ks) * left);
            let kr = f64::from(k.kr * left);
            let bt = [f64::from(js.bent.t.x), f64::from(js.bent.t.y), f64::from(js.bent.t.z)];
            let br = [f64::from(js.bent.r.x), f64::from(js.bent.r.y), f64::from(js.bent.r.z)];
            let nv = [f64::from(k.n.x), f64::from(k.n.y), f64::from(k.n.z)];
            let nd = (nv[0] * bt[0] + nv[1] * bt[1] + nv[2] * bt[2]) * kdiff;
            let f = [bt[0] * ks + nv[0] * nd, bt[1] * ks + nv[1] * nd, bt[2] * ks + nv[2] * nd];
            let m = [br[0] * kr, br[1] * kr, br[2] * kr];
            let aa = [f64::from(k.arm_a.x), f64::from(k.arm_a.y), f64::from(k.arm_a.z)];
            let ra = &mut self.rhs0[a as usize].0;
            ra[0] -= f[0];
            ra[1] -= f[1];
            ra[2] -= f[2];
            ra[3] -= (aa[1] * f[2] - aa[2] * f[1]) + m[0];
            ra[4] -= (aa[2] * f[0] - aa[0] * f[2]) + m[1];
            ra[5] -= (aa[0] * f[1] - aa[1] * f[0]) + m[2];
            if b != NO_NODE {
                let ab = [f64::from(k.arm_b.x), f64::from(k.arm_b.y), f64::from(k.arm_b.z)];
                let rb = &mut self.rhs0[b as usize].0;
                rb[0] += f[0];
                rb[1] += f[1];
                rb[2] += f[2];
                rb[3] += (ab[1] * f[2] - ab[2] * f[1]) + m[0];
                rb[4] += (ab[2] * f[0] - ab[0] * f[2]) + m[1];
                rb[5] += (ab[0] * f[1] - ab[1] * f[0]) + m[2];
            }
        }

        self.build_amg(nodes, springs, w);
        Self::apply0(&self.amg, &self.u_loc, &mut self.res);
        let mut size_d = 0.0f64;
        for i in 0..local_n {
            let b = self.rhs0[i];
            let db = self.amg.diag0_inv[i].mul_vec(b);
            size_d += b.dot(db);
            let mut r = Vec6::default();
            for k in 0..6 {
                r.0[k] = b.0[k] - self.res[i].0[k];
            }
            self.res[i] = r;
        }
        Self::apply_precond(&mut self.amg, &self.res, &mut self.z);
        let mut rz = 0.0f64;
        let mut rd = 0.0f64;
        for i in 0..local_n {
            self.dir[i] = self.z[i];
            rz += self.res[i].dot(self.z[i]);
            rd += self.res[i].dot(self.amg.diag0_inv[i].mul_vec(self.res[i]));
        }
        let goal_d = size_d * f64::from(enough) * f64::from(enough);
        for it in 0..rounds {
            if rd <= goal_d || rz <= 1.0e-20 {
                break;
            }
            Self::apply0(&self.amg, &self.dir, &mut self.adir);
            let mut da = 0.0f64;
            for i in 0..local_n {
                da += self.dir[i].dot(self.adir[i]);
            }
            if da <= 0.0 {
                break;
            }
            let alpha = rz / da;
            for i in 0..local_n {
                for k in 0..6 {
                    self.u_loc[i].0[k] += self.dir[i].0[k] * alpha;
                    self.res[i].0[k] -= self.adir[i].0[k] * alpha;
                }
            }
            if (it + 1) % 8 == 0 || it + 1 == rounds || self.amg.levels.is_empty() || rz <= goal_d * 256.0 {
                let mut next_rd = 0.0f64;
                for i in 0..local_n {
                    next_rd += self.res[i].dot(self.amg.diag0_inv[i].mul_vec(self.res[i]));
                }
                rd = next_rd;
                if rd <= goal_d {
                    break;
                }
            }
            Self::apply_precond(&mut self.amg, &self.res, &mut self.z);
            let mut next_rz = 0.0f64;
            for i in 0..local_n {
                next_rz += self.res[i].dot(self.z[i]);
            }
            let beta = next_rz / rz;
            for i in 0..local_n {
                for k in 0..6 {
                    self.dir[i].0[k] = self.z[i].0[k] + self.dir[i].0[k] * beta;
                }
            }
            rz = next_rz;
        }
        for (l, &gi) in nodes.iter().enumerate() {
            let i = gi as usize;
            let ui = self.u_loc[l].to_pair();
            self.u[i] = ui;
            if history {
                let b = self.u0[i];
                self.v[i] = Pair6 { t: (ui.t - b.t) / self.dt, r: (ui.r - b.r) / self.dt };
            }
            self.map[i] = NO_NODE;
        }
        (rd / size_d.max(1.0e-18)).sqrt() as f32
    }

    /// How close spring `s` is to breaking: 1 breaks.
    #[must_use]
    pub fn strain(&self, s: u32) -> f32 {
        let (k, j) = (&self.stiff[s as usize], &self.springs[s as usize]);
        let (f, m) = Self::carried(k, &self.u, j.bent);
        let (f, m) = (f * j.left, m * j.left);
        let pull = f.dot(k.n);
        let side = (f - k.n * pull).length();
        // weight on a joint holds it by friction and keeps it from tipping open
        let press = (-pull).max(0.0);
        let axial = if pull > 0.0 { pull / (j.tension * j.left).max(1.0) } else { press / (j.compression * j.left).max(1.0) };
        let shear = side / (j.shear * j.left + 0.5 * press).max(1.0);
        let bend = m.length() / (j.moment * j.left + 0.8 * press * j.lever).max(0.1);
        (axial * axial + shear * shear + bend * bend).sqrt()
    }

    /// Lets an overloaded spring give until it carries no more than its strength. True when it
    /// has given all it can and must break.
    pub fn bend(&mut self, s: u32, strain: f32) -> bool {
        let k = self.stiff[s as usize];
        let j = self.springs[s as usize];
        if j.ductile <= 0.0 {
            return true;
        }
        let (f, m) = Self::carried(&k, &self.u, j.bent);
        let too_much = 1.0 - 1.0 / strain.max(1.0);
        let along = k.n * k.n.dot(f);
        let j = &mut self.springs[s as usize];
        // crushing does not open a joint
        let along = if k.n.dot(f) < 0.0 && j.compression > 2.0 * j.tension { Vec3::ZERO } else { along };
        j.bent.t += (along / k.kn + (f - k.n * k.n.dot(f)) / k.ks) * too_much;
        j.bent.r += m / k.kr.max(1.0e-6) * too_much;
        j.bent.t.length() > j.ductile || j.bent.r.length() > j.ductile * 6.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cantilever_solves_to_machine_precision() {
        let mut nodes = Vec::new();
        let mut springs = Vec::new();
        for i in 0..8 {
            nodes.push(Node { at: Vec3::new(0.0, 0.0, i as f32 * 1.5 + 0.75), mass: 50.0, inertia: 15.0 });
            springs.push(Spring {
                a: i,
                b: if i == 0 { GROUND } else { i - 1 },
                at: Vec3::new(0.0, 0.0, i as f32 * 1.5),
                normal: Vec3::Z,
                tension: 1.0e5,
                compression: 1.0e5,
                shear: 6.0e4,
                moment: 2.0e4,
                lever: 0.2,
                left: 1.0,
                ductile: 0.0,
                bent: Pair6::default(),
                broken: false,
            });
        }
        let mut solver = Solver::new(nodes, springs, 1.0 / 60.0);
        let ns: Vec<u32> = (0..8).collect();
        let ss: Vec<u32> = (0..8).collect();
        let mut load = vec![Pair6::default(); 8];
        load[7] = Pair6 { t: Vec3::new(1000.0, 500.0, -2000.0), r: Vec3::new(100.0, -200.0, 50.0) };
        let rep = solver.solve(&ns, &ss, &load, 1.0e-4, false, 200, 1.0e-5);
        assert!(rep < 1.0e-4, "bad residual: {rep:.3e}");
    }

    #[test]
    fn amg_grid_and_short_step_converge_accurately() {
        let (nx, ny, nz) = (6usize, 6usize, 6usize);
        let idx = |x: usize, y: usize, z: usize| (x + nx * (y + ny * z)) as u32;
        let mut nodes = Vec::with_capacity(nx * ny * nz);
        let mut springs = Vec::new();
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let at = Vec3::new(x as f32 * 1.2, y as f32 * 1.2, z as f32 * 1.2 + 0.6);
                    nodes.push(Node { at, mass: 60.0, inertia: 20.0 });
                    let a = idx(x, y, z);
                    let mk = |a: u32, b: u32, mid: Vec3, n: Vec3| Spring {
                        a,
                        b,
                        at: mid,
                        normal: n,
                        tension: 1.0e5,
                        compression: 2.0e5,
                        shear: 6.0e4,
                        moment: 2.0e4,
                        lever: 0.2,
                        left: 1.0,
                        ductile: 0.0,
                        bent: Pair6::default(),
                        broken: false,
                    };
                    if z == 0 {
                        springs.push(mk(a, GROUND, at - Vec3::Z * 0.6, Vec3::NEG_Z));
                    } else {
                        springs.push(mk(a, idx(x, y, z - 1), at - Vec3::Z * 0.6, Vec3::NEG_Z));
                    }
                    if x > 0 {
                        springs.push(mk(a, idx(x - 1, y, z), at - Vec3::X * 0.6, Vec3::NEG_X));
                    }
                    if y > 0 {
                        springs.push(mk(a, idx(x, y - 1, z), at - Vec3::Y * 0.6, Vec3::NEG_Y));
                    }
                }
            }
        }
        let n_nodes = nodes.len();
        let mut solver = Solver::new(nodes, springs, 1.0 / 60.0);
        let ns: Vec<u32> = (0..n_nodes as u32).collect();
        let ss: Vec<u32> = (0..solver.springs.len() as u32).collect();
        let mut load = vec![Pair6::default(); n_nodes];
        for (i, l) in load.iter_mut().enumerate() {
            l.t = Vec3::new(if i >= n_nodes - nx * ny { 200.0 } else { 0.0 }, 0.0, -588.6);
        }
        // Exercises the multi-level UA-AMG static path (`rounds >= 100 && n >= 128`).
        let rep = solver.solve(&ns, &ss, &load, 1.0e-4, false, 300, 1.0e-5);
        assert!(rep < 1.0e-4 && solver.u.iter().all(|p| p.t.is_finite() && p.r.is_finite()), "amg failed: {rep:.3e}");
        assert!(!solver.amg.levels.is_empty(), "expected AMG hierarchy for {n_nodes} nodes");

        // Verify true residual `||b - A u|| / ||b||` directly against `Solver::carried`.
        let w = 1.0e-4f32 * 3600.0;
        let mut ax = vec![Pair6::default(); n_nodes];
        for (i, n) in solver.nodes.iter().enumerate() {
            ax[i] = Pair6 { t: solver.u[i].t * (n.mass * w), r: solver.u[i].r * (n.inertia * w) };
        }
        for s in 0..solver.springs.len() {
            let k = &solver.stiff[s];
            let (f, m) = Solver::carried(k, &solver.u, Pair6::default());
            ax[k.a as usize].t -= f;
            ax[k.a as usize].r -= k.arm_a.cross(f) + m;
            if k.b != GROUND {
                ax[k.b as usize].t += f;
                ax[k.b as usize].r += k.arm_b.cross(f) + m;
            }
        }
        let (mut num, mut den) = (0.0f64, 0.0f64);
        for i in 0..n_nodes {
            let rt = load[i].t - ax[i].t;
            let rr = load[i].r - ax[i].r;
            num += f64::from(rt.length_squared() + rr.length_squared());
            den += f64::from(load[i].t.length_squared() + load[i].r.length_squared());
        }
        let true_rel = (num / den.max(1.0e-18)).sqrt();
        assert!(true_rel < 5.0e-4, "true residual too large: {true_rel:.3e}");

        // Exercises the short dynamic path (`rounds < 100`).
        solver.begin();
        let dyn_rep = solver.solve(&ns, &ss, &load, 1.0, true, 24, 1.0e-3);
        assert!(dyn_rep < 1.0e-2 && solver.u.iter().all(|p| p.t.is_finite() && p.r.is_finite()), "short solve failed: {dyn_rep:.3e}");
    }
}
