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

const SQRT_ONE_MINUS_SIDEWAYS: f32 = 0.774_596_7;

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
    /// `1.45 * K^-1 = [m00, m01, m11]`.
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
fn update_color_range(
    nodes: &[SolverNode],
    u: &[std::sync::atomic::AtomicU64],
    lo: usize,
    hi: usize,
    f: f32,
) {
    use std::sync::atomic::Ordering::Relaxed;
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
    }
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
            if l > 1.0 {
                out.push((l, sp.s as usize));
            }
        }
    }
}

impl Net {
    /// Break the layer that `layer(x, z)` describes.
    #[must_use]
    pub fn fracture(&self, layer: impl Fn(f32, f32) -> Layer) -> Broken {
        use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering::Relaxed};
        use std::sync::{Barrier, Mutex, RwLock};
        let p = self.pitch;
        let row_p = p * ROW;
        let nx = (self.size[0] / p) as usize + 2;
        let nz = (self.size[1] / row_p) as usize + 2;
        let n = nx * nz;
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
                at.push(layer(q[0], q[1]));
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
            vec![[0.0f32; 2]; 3 * n],
            vec![[0.0f32; 2]; 3 * n],
            vec![u32::MAX; 3 * n],
        );
        let mut own = vec![[0.0f32; 2]; 3 * n];
        let mut inv_len = vec![1.0f32; 3 * n];
        let mut hold = vec![1.0f32; 3 * n];
        let mut into = vec![[u32::MAX; 3]; n];
        for j in 0..nz {
            for i in 0..nx {
                let k = j * nx + i;
                for d in 0..3 {
                    let Some(o) = to_ij(i, j, k, d) else { continue };
                    let e = [node[o][0] - node[k][0], node[o][1] - node[k][1]];
                    let l = (e[0] * e[0] + e[1] * e[1]).sqrt();
                    let inv_l = 1.0 / l;
                    let s = 3 * k + d;
                    let dd = [e[0] * inv_l, e[1] * inv_l];
                    dir[s] = dd;
                    inv_len[s] = inv_l;
                    let (a, b) = (at[k], at[o]);
                    // along the spring and across it
                    let pull = [0, 1].map(|c| 0.5 * (a.shrink[c] + b.shrink[c]) * dd[c]);
                    let o0 = pull[0] * dd[0] + pull[1] * dd[1];
                    let o1 = pull[1] * dd[0] - pull[0] * dd[1];
                    own[s] = [o0, o1];
                    own_len[s] = [o0 * l, o1 * l];
                    hold[s] = 0.5 * (a.strength + b.strength) * (0.88 + 0.24 * rng.f());
                    other[s] = o as u32;
                    into[o][d] = s as u32;
                }
            }
        }
        // where nothing shrinks, nothing moves; group live nodes by 3-coloring
        let mut buckets: [Vec<usize>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for j in 0..nz {
            let row = j * nx;
            for i in 0..nx {
                let k = row + i;
                if at[k].shrink[0].max(at[k].shrink[1]) > 0.02 * at[k].strength {
                    buckets[node_color(i, j)].push(k);
                }
            }
        }
        let c_start = [0, buckets[0].len(), buckets[0].len() + buckets[1].len()];
        let c_end = [c_start[1], c_start[2], c_start[2] + buckets[2].len()];
        let live_len = c_end[2];
        let mut live = Vec::with_capacity(live_len);
        for b in buckets {
            live.extend(b);
        }
        let sentinel = live_len as u32;
        let mut to_live = vec![sentinel; n];
        for (kl, &k) in live.iter().enumerate() {
            to_live[k] = kl as u32;
        }
        let ground = (p / self.reach).powi(2) * 1.5;
        let u: Vec<AtomicU64> = (0..=live_len).map(|_| AtomicU64::new(0)).collect();
        let whole: Vec<bool> = other.iter().map(|&o| o != u32::MAX).collect();
        let rebuild_node = |kl: usize, whole: &[bool], nodes: &mut [SolverNode]| {
            let k = live[kl];
            let (mut kxx, mut kxz, mut kzz) = (ground, 0.0f32, ground);
            let (mut rx, mut rz) = (0.0f32, 0.0f32);
            let mut slot = 0usize;
            let mut nbr = [sentinel; 6];
            let mut pv = [[0.0f32; 2]; 6];
            for d in 0..3 {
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
                let s = into[k][d];
                if s != u32::MAX && whole[s as usize] {
                    let s = s as usize;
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
            let inv_det = 1.45 / (kxx * kzz - kxz * kxz).max(1e-12);
            nodes[kl] = SolverNode {
                nbr,
                p: pv,
                m: [kzz * inv_det, -kxz * inv_det, kxx * inv_det],
                rhs: [rx, rz],
            };
        };
        let mut nodes = vec![SolverNode { nbr: [sentinel; 6], p: [[0.0; 2]; 6], m: [0.0; 3], rhs: [0.0; 2] }; live_len];
        for kl in 0..live_len {
            rebuild_node(kl, &whole, &mut nodes);
        }
        // Build `live_springs` in ascending original `s` order so tie-breaking matches.
        let mut live_springs: Vec<SpringHot> = Vec::with_capacity(live_len * 3);
        for k in 0..n {
            let a = to_live[k];
            if a == sentinel {
                continue;
            }
            for d in 0..3 {
                let s = 3 * k + d;
                if whole[s] {
                    let h = hold[s];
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
        let block = self.reach.max(2.0 * p);
        let inv_block = 1.0 / block;
        let (bx, bz) = ((self.size[0] / block) as usize + 4, (self.size[1] / block) as usize + 4);
        let settle = ((self.reach / p) as usize).clamp(3, 10);
        let state = RwLock::new(SolveState { nodes, live_springs, whole });
        let n_threads = if live_len >= 40_000 { 4 } else if live_len >= 12_000 { 2 } else { 1 };
        let apply_breaks = |st: &mut SolveState, over_list: &mut Vec<(f32, usize)>, worst: &mut Vec<(f32, usize)>, round: u32| {
            // One spring at a time breaks within the reach of another's relief: the worst.
            // Otherwise everything overloaded would snap at once, and no crack would run.
            let shift = [0.618_034, 0.754_878].map(|m| (round as f32 * m).fract());
            worst.fill((1.0, usize::MAX));
            over_list.sort_unstable_by_key(|x| x.1);
            for &(l, s) in over_list.iter() {
                let q = node[s / 3];
                let i = ((q[0] - self.from[0]) * inv_block + 1.0 + shift[0]).max(0.0) as usize;
                let j = ((q[1] - self.from[1]) * inv_block + 1.0 + shift[1]).max(0.0) as usize;
                let w = &mut worst[j.min(bz - 1) * bx + i.min(bx - 1)];
                if l > w.0 {
                    *w = (l, s);
                }
            }
            let mut broke = false;
            for &(_, s) in worst.iter() {
                if s != usize::MAX {
                    st.whole[s] = false;
                    broke = true;
                    let la = to_live[s / 3];
                    if la != sentinel {
                        rebuild_node(la as usize, &st.whole, &mut st.nodes);
                    }
                    let lb = to_live[other[s] as usize];
                    if lb != sentinel {
                        rebuild_node(lb as usize, &st.whole, &mut st.nodes);
                    }
                }
            }
            if broke {
                let whole = &st.whole;
                st.live_springs.retain(|sp| whole[sp.s as usize]);
            }
        };
        if n_threads == 1 {
            let mut st = state.write().expect("state");
            let mut worst = vec![(1.0f32, usize::MAX); bx * bz];
            let mut over_list: Vec<(f32, usize)> = Vec::new();
            for step in 1..=self.steps {
                let f = step as f32 / self.steps as f32;
                for round in 0..2000u32 {
                    for _ in 0..settle {
                        for c in 0..3 {
                            update_color_range(&st.nodes, &u, c_start[c], c_end[c], f);
                        }
                    }
                    over_list.clear();
                    check_springs_slice(&st.live_springs, &u, f, &mut over_list);
                    if over_list.is_empty() {
                        break;
                    }
                    apply_breaks(&mut st, &mut over_list, &mut worst, round);
                }
            }
        } else {
            let barrier = Barrier::new(n_threads);
            let any_over = AtomicBool::new(false);
            let cmd = AtomicU8::new(0); // 0 continue, 1 break round loop
            let over_sink: Mutex<Vec<(f32, usize)>> = Mutex::new(Vec::new());
            let steps = self.steps;
            let state_ref = &state;
            let u_ref = &u;
            let barrier_ref = &barrier;
            let any_over_ref = &any_over;
            let cmd_ref = &cmd;
            let over_sink_ref = &over_sink;
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(n_threads - 1);
                for tid in 1..n_threads {
                    handles.push(scope.spawn(move || {
                        let mut local_over = Vec::new();
                        for step in 1..=steps {
                            let f = step as f32 / steps as f32;
                            for _round in 0..2000u32 {
                                {
                                    let st = state_ref.read().expect("state");
                                    for _ in 0..settle {
                                        for c in 0..3 {
                                            let len = c_end[c] - c_start[c];
                                            let lo = c_start[c] + len * tid / n_threads;
                                            let hi = c_start[c] + len * (tid + 1) / n_threads;
                                            update_color_range(&st.nodes, u_ref, lo, hi, f);
                                            barrier_ref.wait();
                                        }
                                    }
                                    let slen = st.live_springs.len();
                                    let slo = slen * tid / n_threads;
                                    let shi = slen * (tid + 1) / n_threads;
                                    local_over.clear();
                                    check_springs_slice(&st.live_springs[slo..shi], u_ref, f, &mut local_over);
                                    if !local_over.is_empty() {
                                        over_sink_ref.lock().expect("sink").extend_from_slice(&local_over);
                                        any_over_ref.store(true, Relaxed);
                                    }
                                }
                                barrier_ref.wait();
                                barrier_ref.wait();
                                if cmd_ref.load(Relaxed) == 1 {
                                    break;
                                }
                            }
                        }
                    }));
                }
                let mut local_over = Vec::new();
                let mut worst = vec![(1.0f32, usize::MAX); bx * bz];
                let mut merged = Vec::new();
                for step in 1..=steps {
                    let f = step as f32 / steps as f32;
                    for round in 0..2000u32 {
                        {
                            let st = state_ref.read().expect("state");
                            for _ in 0..settle {
                                for c in 0..3 {
                                    let len = c_end[c] - c_start[c];
                                    let lo = c_start[c];
                                    let hi = c_start[c] + len / n_threads;
                                    update_color_range(&st.nodes, u_ref, lo, hi, f);
                                    barrier_ref.wait();
                                }
                            }
                            let slen = st.live_springs.len();
                            let shi = slen / n_threads;
                            local_over.clear();
                            check_springs_slice(&st.live_springs[..shi], u_ref, f, &mut local_over);
                            if !local_over.is_empty() {
                                over_sink_ref.lock().expect("sink").extend_from_slice(&local_over);
                                any_over_ref.store(true, Relaxed);
                            }
                        }
                        barrier_ref.wait();
                        if !any_over_ref.load(Relaxed) {
                            cmd_ref.store(1, Relaxed);
                            barrier_ref.wait();
                            break;
                        }
                        any_over_ref.store(false, Relaxed);
                        cmd_ref.store(0, Relaxed);
                        {
                            let mut sink = over_sink_ref.lock().expect("sink");
                            merged.clear();
                            merged.append(&mut sink);
                        }
                        {
                            let mut st = state_ref.write().expect("state");
                            apply_breaks(&mut st, &mut merged, &mut worst, round);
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
        let mut side = vec![[u32::MAX; 2]; 3 * n];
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
            for i in 0..nx {
                let k = j * nx + i;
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

#[cfg(test)]
mod tests {
    use super::node_color;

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
}

impl Broken {
    /// The piece at a place, by its nearest node.
    #[must_use]
    pub fn piece_at(&self, x: f32, z: f32) -> Option<u32> {
        let j = ((z - self.from[1]) / (self.pitch * ROW)).round() as isize;
        let i = ((x - self.from[0]) / self.pitch).round() as isize;
        let j0 = (j - 1).max(0) as usize;
        let j1 = (j + 1).min(self.nz as isize - 1);
        let i0 = (i - 2).max(0) as usize;
        let i1 = (i + 1).min(self.nx as isize - 1);
        if j1 < j0 as isize || i1 < i0 as isize {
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
