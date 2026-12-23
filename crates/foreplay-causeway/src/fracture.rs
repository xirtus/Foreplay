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

impl Net {
    /// Break the layer that `layer(x, z)` describes.
    #[must_use]
    pub fn fracture(&self, layer: impl Fn(f32, f32) -> Layer) -> Broken {
        let p = self.pitch;
        let nx = (self.size[0] / p) as usize + 2;
        let nz = (self.size[1] / (p * ROW)) as usize + 2;
        let n = nx * nz;
        let mut rng = Rng(self.seed.wrapping_mul(2_654_435_761) | 1);
        let mut node = Vec::with_capacity(n);
        let mut at = Vec::with_capacity(n);
        for j in 0..nz {
            for i in 0..nx {
                let x = self.from[0] + (i as f32 + 0.5 * (j & 1) as f32) * p;
                let z = self.from[1] + j as f32 * p * ROW;
                let q = [x + (rng.f() - 0.5) * 0.62 * p, z + (rng.f() - 0.5) * 0.62 * p];
                node.push(q);
                at.push(layer(q[0], q[1]));
            }
        }
        // three springs belong to each node: right, down-left, down-right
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
                // along the spring and across it
                let pull = [0, 1].map(|c| 0.5 * (a.shrink[c] + b.shrink[c]) * dir[s][c]);
                own[s] = [pull[0] * dir[s][0] + pull[1] * dir[s][1], pull[1] * dir[s][0] - pull[0] * dir[s][1]];
                hold[s] = 0.5 * (a.strength + b.strength) * (0.88 + 0.24 * rng.f());
                other[s] = o as u32;
            }
        }
        // the springs that end at each node
        let mut into = vec![[u32::MAX; 3]; n];
        for (s, &o) in other.iter().enumerate() {
            if o != u32::MAX {
                into[o as usize][s % 3] = s as u32;
            }
        }
        // where nothing shrinks, nothing moves
        let live: Vec<usize> = (0..n).filter(|&k| at[k].shrink[0].max(at[k].shrink[1]) > 0.02 * at[k].strength).collect();
        let ground = (p / self.reach).powi(2) * 1.5;
        let mut u = vec![[0.0f32; 2]; n];
        let mut whole: Vec<bool> = other.iter().map(|&o| o != u32::MAX).collect();
        let mut load = vec![0.0f32; 3 * n];
        let strain = |u: &[[f32; 2]], s: usize, f: f32| {
            let (a, b) = (u[s / 3], u[other[s] as usize]);
            let (d, e) = (dir[s], [b[0] - a[0], b[1] - a[1]]);
            [(d[0] * e[0] + d[1] * e[1]) / len[s] + own[s][0] * f, (d[0] * e[1] - d[1] * e[0]) / len[s] + own[s][1] * f]
        };
        let block = self.reach.max(2.0 * p);
        let (bx, bz) = ((self.size[0] / block) as usize + 4, (self.size[1] / block) as usize + 4);
        let mut worst = vec![(1.0f32, usize::MAX); bx * bz];
        let settle = ((self.reach / p) as usize).clamp(3, 10);
        for step in 1..=self.steps {
            let f = step as f32 / self.steps as f32;
            for round in 0..2000u32 {
                for _ in 0..settle {
                    for &k in &live {
                        // minimise this node's energy with the others held, and overshoot
                        let (mut fx, mut fz, mut kxx, mut kxz, mut kzz) = (0.0, 0.0, ground, 0.0, ground);
                        fx -= ground * u[k][0];
                        fz -= ground * u[k][1];
                        let mut pull = |s: usize, sign: f32| {
                            let e = strain(&u, s, f).map(|e| e * len[s]);
                            let d = dir[s];
                            fx += sign * (e[0] * d[0] - SIDEWAYS * e[1] * d[1]);
                            fz += sign * (e[0] * d[1] + SIDEWAYS * e[1] * d[0]);
                            kxx += d[0] * d[0] + SIDEWAYS * d[1] * d[1];
                            kxz += (1.0 - SIDEWAYS) * d[0] * d[1];
                            kzz += d[1] * d[1] + SIDEWAYS * d[0] * d[0];
                        };
                        for d in 0..3 {
                            if whole[3 * k + d] {
                                pull(3 * k + d, 1.0);
                            }
                            let s = into[k][d];
                            if s != u32::MAX && whole[s as usize] {
                                pull(s as usize, -1.0);
                            }
                        }
                        let det = (kxx * kzz - kxz * kxz).max(1e-12);
                        u[k][0] += 1.45 * (kzz * fx - kxz * fz) / det;
                        u[k][1] += 1.45 * (kxx * fz - kxz * fx) / det;
                    }
                }
                let mut over = false;
                for s in live.iter().flat_map(|&k| 3 * k..3 * k + 3) {
                    load[s] = if whole[s] {
                        let e = strain(&u, s, f);
                        (e[0].max(0.0).powi(2) + SIDEWAYS * e[1] * e[1]).sqrt() / hold[s]
                    } else {
                        0.0
                    };
                    over |= load[s] > 1.0;
                }
                if !over {
                    break;
                }
                // One spring at a time breaks within the reach of another's relief: the worst.
                // Otherwise everything overloaded would snap at once, and no crack would run.
                let shift = [0.618_034, 0.754_878].map(|m| (round as f32 * m).fract());
                worst.fill((1.0, usize::MAX));
                for (s, &l) in load.iter().enumerate() {
                    if l > 1.0 {
                        let q = node[s / 3];
                        let i = ((q[0] - self.from[0]) / block + 1.0 + shift[0]).max(0.0) as usize;
                        let j = ((q[1] - self.from[1]) / block + 1.0 + shift[1]).max(0.0) as usize;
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
        // the middles of the triangles on either side of each spring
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
        // springs whose broken ends touch are one crack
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
        // a crack closes to nothing at its tip
        let open = |e: u32| match wide[e as usize] {
            [_, 1.0] => 0.0,
            [w, c] => w / c,
        };
        let cracks = broken
            .iter()
            .filter_map(|&s| {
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
        Broken { cracks, nx, nz, from: self.from, pitch: p, node, piece, pieces }
    }
}

impl Broken {
    /// The piece at a place, by its nearest node.
    #[must_use]
    pub fn piece_at(&self, x: f32, z: f32) -> Option<u32> {
        let j = ((z - self.from[1]) / (self.pitch * ROW)).round() as isize;
        let i = ((x - self.from[0]) / self.pitch).round() as isize;
        let mut best = (self.pitch * self.pitch * 2.25, None);
        for j in j - 1..=j + 1 {
            for i in i - 2..=i + 1 {
                if i < 0 || j < 0 || i as usize >= self.nx || j as usize >= self.nz {
                    continue;
                }
                let k = j as usize * self.nx + i as usize;
                let d = (self.node[k][0] - x).powi(2) + (self.node[k][1] - z).powi(2);
                if d < best.0 {
                    best = (d, Some(self.piece[k]));
                }
            }
        }
        best.1
    }
}
