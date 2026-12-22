//! Signed-distance sand: handfuls on dense grids, castles on sparse bricks.
//! Adding sand is a polynomial smooth union, digging a smooth subtraction, padding a local
//! smoothing of the field. Meshes come from surface nets.
use crate::util::*;
use std::collections::HashMap;

/// One mesh, 8 floats per vertex: position, normal, cavity (curvature), density tint.
#[derive(Debug, Default, Clone)]
pub struct Mesh {
    pub v: Vec<f32>,
    pub i: Vec<u32>,
}

/// Naive surface nets over a dense grid; `vox` in metres, `org` is the position of sample 0.
pub fn surface_nets(
    phi: &[f32],
    d: [usize; 3],
    vox: f32,
    org: V3,
    lo: [usize; 3],
    hi: [usize; 3],
    scratch: &mut Vec<u32>,
    out: &mut Mesh,
) {
    out.v.clear();
    out.i.clear();
    let (nx, ny, nz) = (d[0], d[1], d[2]);
    let (sy, sz) = (nx, nx * ny);
    scratch.clear();
    scratch.resize(nx * ny * nz, u32::MAX);
    let cl = |a: isize, n: usize| a.clamp(0, n as isize - 1) as usize;
    let at = |x: isize, y: isize, z: isize| phi[cl(z, nz) * sz + cl(y, ny) * sy + cl(x, nx)];
    for z in lo[2]..hi[2] {
        for y in lo[1]..hi[1] {
            let row = z * sz + y * sy;
            for x in lo[0]..hi[0] {
                let k = row + x;
                let c = [
                    phi[k],
                    phi[k + 1],
                    phi[k + sy],
                    phi[k + sy + 1],
                    phi[k + sz],
                    phi[k + sz + 1],
                    phi[k + sz + sy],
                    phi[k + sz + sy + 1],
                ];
                let mut mask = 0;
                for (b, v) in c.iter().enumerate() {
                    if *v < 0.0 {
                        mask |= 1 << b;
                    }
                }
                if mask == 0 || mask == 255 {
                    continue;
                }
                let (mut p, mut n) = (v3(0.0, 0.0, 0.0), 0.0);
                const E: [(usize, usize); 12] = [
                    (0, 1),
                    (2, 3),
                    (4, 5),
                    (6, 7),
                    (0, 2),
                    (1, 3),
                    (4, 6),
                    (5, 7),
                    (0, 4),
                    (1, 5),
                    (2, 6),
                    (3, 7),
                ];
                for (a, b) in E {
                    if (c[a] < 0.0) != (c[b] < 0.0) {
                        let t = c[a] / (c[a] - c[b]);
                        let pa = v3((a & 1) as f32, ((a >> 1) & 1) as f32, ((a >> 2) & 1) as f32);
                        let pb = v3((b & 1) as f32, ((b >> 1) & 1) as f32, ((b >> 2) & 1) as f32);
                        p += pa + (pb - pa) * t;
                        n += 1.0;
                    }
                }
                p = p * (1.0 / n);
                let g = p + v3(x as f32, y as f32, z as f32);
                // trilinear gradient on a one-voxel stencil
                let tri = |q: V3| {
                    let (fx, fy, fz) = (q.x.floor(), q.y.floor(), q.z.floor());
                    let (ix, iy, iz) = (fx as isize, fy as isize, fz as isize);
                    let (u, v, w) = (q.x - fx, q.y - fy, q.z - fz);
                    let a = lerp(
                        lerp(at(ix, iy, iz), at(ix + 1, iy, iz), u),
                        lerp(at(ix, iy + 1, iz), at(ix + 1, iy + 1, iz), u),
                        v,
                    );
                    let b = lerp(
                        lerp(at(ix, iy, iz + 1), at(ix + 1, iy, iz + 1), u),
                        lerp(at(ix, iy + 1, iz + 1), at(ix + 1, iy + 1, iz + 1), u),
                        v,
                    );
                    lerp(a, b, w)
                };
                let e = 0.9;
                let (xp, xm) = (tri(g + v3(e, 0.0, 0.0)), tri(g - v3(e, 0.0, 0.0)));
                let (yp, ym) = (tri(g + v3(0.0, e, 0.0)), tri(g - v3(0.0, e, 0.0)));
                let (zp, zm) = (tri(g + v3(0.0, 0.0, e)), tri(g - v3(0.0, 0.0, e)));
                let nn = v3(xp - xm, yp - ym, zp - zm).norm();
                // cavity: how much solid sits two voxels out along the normal
                let far = tri(g + nn * 2.5) / vox;
                let cav = clamp(1.0 - far / 2.5, -1.0, 1.0);
                scratch[k] = (out.v.len() / 8) as u32;
                let w = org + g * vox;
                out.v
                    .extend_from_slice(&[w.x, w.y, w.z, nn.x, nn.y, nn.z, cav, 0.0]);
            }
        }
    }
    let mut quad = |a: u32, b: u32, c: u32, d: u32, flip: bool| {
        if a == u32::MAX || b == u32::MAX || c == u32::MAX || d == u32::MAX {
            return;
        }
        if flip {
            out.i.extend_from_slice(&[a, b, c, a, c, d]);
        } else {
            out.i.extend_from_slice(&[a, c, b, a, d, c]);
        }
    };
    for z in lo[2] + 1..hi[2] {
        for y in lo[1] + 1..hi[1] {
            for x in lo[0] + 1..hi[0] {
                let k = z * sz + y * sy + x;
                let s = phi[k] < 0.0;
                if s != (phi[k + 1] < 0.0) {
                    quad(
                        scratch[k],
                        scratch[k - sy],
                        scratch[k - sy - sz],
                        scratch[k - sz],
                        s,
                    );
                }
                if s != (phi[k + sy] < 0.0) {
                    quad(
                        scratch[k],
                        scratch[k - sz],
                        scratch[k - 1 - sz],
                        scratch[k - 1],
                        s,
                    );
                }
                if s != (phi[k + sz] < 0.0) {
                    quad(
                        scratch[k],
                        scratch[k - 1],
                        scratch[k - 1 - sy],
                        scratch[k - sy],
                        s,
                    );
                }
            }
        }
    }
}

/// Sand clod: an ellipsoid roughened by noise and nicked by a few random planes, so that no two
/// handfuls or chunks look the same.
#[derive(Debug, Clone, Copy)]
pub struct Blob {
    pub c: V3,
    pub r: V3,
    pub q: Q,
    pub rough: f32,
    pub facets: f32,
    pub seed: f32,
}
impl Blob {
    pub fn sd(&self, p: V3) -> f32 {
        let l = qrot(qconj(self.q), p - self.c);
        let r = self.r;
        let m = r.x.min(r.y).min(r.z);
        let k = v3(l.x / r.x, l.y / r.y, l.z / r.z);
        let q = k.len();
        let mut d = if q > 1e-4 {
            let g = v3(l.x / (r.x * r.x), l.y / (r.y * r.y), l.z / (r.z * r.z)).len();
            q * (q - 1.0) / g.max(1e-6)
        } else {
            -m
        };
        if d > m * 1.5 {
            return d;
        }
        if self.facets > 0.0 {
            let mut rg = Rng((self.seed * 7919.0) as u32 | 1);
            for _ in 0..7 {
                let n = rg.dir();
                let ext = v3(n.x * r.x, n.y * r.y, n.z * r.z).len();
                let e = l.dot(n) - ext * (1.0 - self.facets * (0.10 + 0.40 * rg.f()));
                d = -smin(-d, -e, m * 0.10); // smooth maximum: a cleaved face
            }
        }
        if self.rough > 0.0 {
            let s = 1.0 / m;
            d += self.rough
                * m
                * (0.34 * fbm3(l * (1.6 * s) + v3(self.seed, 0.0, self.seed * 1.7), 3)
                    + 0.10 * vn3(l * (8.0 * s) + v3(0.0, self.seed, 0.0)));
        }
        d
    }
}

/// Shapes that tools leave behind. All stand on `c`, turned by `yaw`.
#[derive(Debug, Clone, Copy)]
pub struct Solid {
    pub kind: u8, // 0 bucket tower, 1 slab, 2 arch or window cutter, 3 cone
    pub c: V3,
    pub yaw: f32,
    pub a: f32, // bottom radius, or half width
    pub b: f32, // top radius, or half depth
    pub h: f32,
    pub detail: f32, // crenels on a tower
    pub rough: f32,
    pub seed: f32,
}
impl Solid {
    pub fn radius(&self) -> f32 {
        (self.a.max(self.b) * 1.5).max(self.h)
    }
    /// Half extents across the ground, so an edit visits only the voxels a shape can reach.
    pub fn reach(&self) -> (f32, f32) {
        let (s, c) = (self.yaw.dsin().abs(), self.yaw.dcos().abs());
        match self.kind {
            0 | 3 => (self.a.max(self.b) + 0.008, self.a.max(self.b) + 0.008),
            _ => (
                c * self.a + s * self.b + 0.008,
                s * self.a + c * self.b + 0.008,
            ),
        }
    }
    pub fn sd(&self, p: V3) -> f32 {
        let q = p - self.c;
        let (s, c) = (self.yaw.dsin(), self.yaw.dcos());
        let l = v3(q.x * c - q.z * s, q.y, q.x * s + q.z * c);
        let mut d = match self.kind {
            0 | 3 => {
                let r = (l.x * l.x + l.z * l.z).sqrt();
                let t = clamp(l.y / self.h, 0.0, 1.0);
                let rad = lerp(self.a, self.b, t);
                // the lip and the two hoops a toy bucket leaves
                let hoop = if self.detail > 0.0 {
                    0.004 * (-((t - 0.16) * 22.0).powi(2)).dexp()
                        - 0.003 * (-((t - 0.24) * 26.0).powi(2)).dexp()
                } else {
                    0.0
                };
                let slope = (self.a - self.b) / self.h;
                let side = (r - rad - hoop) / (1.0 + slope * slope).sqrt();
                let mut d = side.max(l.y - self.h).max(-l.y - 0.02);
                if self.detail > 0.0 {
                    // crenels: a ring wall with notches
                    let ring = (r - (self.b - 0.018)).abs() - 0.017;
                    let a = l.z.datan2(l.x) * self.detail / std::f32::consts::TAU;
                    let f = (a - a.floor() - 0.5).abs() - 0.27; // merlon width
                    let arc = f * std::f32::consts::TAU / self.detail * self.b;
                    let wall = ring
                        .max(arc)
                        .max(l.y - self.h - 0.032)
                        .max(self.h - 0.01 - l.y);
                    d = smin(d, wall, 0.006);
                }
                d
            }
            1 => {
                let e = v3(
                    l.x.abs() - self.a,
                    (l.y - self.h * 0.5).abs() - self.h * 0.5,
                    l.z.abs() - self.b,
                );
                v3(e.x.max(0.0), e.y.max(0.0), e.z.max(0.0)).len() + e.x.max(e.y).max(e.z).min(0.0)
            }
            _ => {
                // round-headed opening running along z
                let y = l.y - (self.h - self.a);
                let r = if y > 0.0 {
                    (l.x * l.x + y * y).sqrt()
                } else {
                    l.x.abs()
                } - self.a;
                r.max(l.z.abs() - self.b).max(-l.y - 0.02)
            }
        };
        if self.rough > 0.0 {
            d += self.rough
                * (0.6 * fbm3(p * 21.0 + v3(self.seed, 0.0, self.seed), 2) + 0.4 * vn3(p * 75.0));
        }
        d
    }
}

pub const BN: usize = 48;
/// A ball in the hand or on the ground, in its own rotating frame.
#[derive(Debug)]
pub struct Ball {
    pub phi: Vec<f32>,
    pub tmp: Vec<f32>,
    pub vox: f32,
    pub mass: f32,
    pub r: f32, // mean radius
    pub pack: f32,
    pub mesh: Mesh,
}
impl Ball {
    pub fn new(vox: f32) -> Ball {
        Ball {
            phi: vec![1.0; BN * BN * BN],
            tmp: vec![0.0; BN * BN * BN],
            vox,
            mass: 0.0,
            r: 0.0,
            pack: 0.0,
            mesh: Mesh::default(),
        }
    }
    pub fn clear(&mut self, vox: f32) {
        self.vox = vox;
        self.phi.iter_mut().for_each(|p| *p = 1.0);
        self.mass = 0.0;
        self.r = 0.0;
        self.pack = 0.0;
    }
    #[inline(always)]
    fn pos(&self, i: usize, j: usize, k: usize) -> V3 {
        let o = (BN as f32 - 1.0) * 0.5;
        v3(
            (i as f32 - o) * self.vox,
            (j as f32 - o) * self.vox,
            (k as f32 - o) * self.vox,
        )
    }
    pub fn half(&self) -> f32 {
        (BN as f32 - 5.0) * 0.5 * self.vox
    }
    pub fn sample(&self, p: V3) -> f32 {
        let o = (BN as f32 - 1.0) * 0.5;
        let g = v3(p.x / self.vox + o, p.y / self.vox + o, p.z / self.vox + o);
        let m = BN as f32 - 1.001;
        let c = v3(clamp(g.x, 0.0, m), clamp(g.y, 0.0, m), clamp(g.z, 0.0, m));
        let out = (g - c).len() * self.vox;
        let (i, j, k) = (c.x as usize, c.y as usize, c.z as usize);
        let (u, v, w) = (c.x - i as f32, c.y - j as f32, c.z - k as f32);
        let b = |a: usize| {
            let p = &self.phi;
            lerp(
                lerp(p[a], p[a + 1], u),
                lerp(p[a + BN], p[a + BN + 1], u),
                v,
            )
        };
        let a = (k * BN + j) * BN + i;
        lerp(b(a), b(a + BN * BN), w) + out
    }
    /// Smooth-union a lump into the ball. `k` is the neck width in metres.
    pub fn add(&mut self, b: &Blob, k: f32, mass: f32) {
        // only near the lump: further out the field is only asked whether it is far
        let (lo, hi) = self.span(b.c, b.c, b.r.x.max(b.r.y).max(b.r.z) * 1.4 + k + 0.03);
        for z in lo[2]..hi[2] {
            for y in lo[1]..hi[1] {
                for x in lo[0]..hi[0] {
                    let p = self.pos(x, y, z);
                    let a = (z * BN + y) * BN + x;
                    self.phi[a] = smin(self.phi[a], b.sd(p), k);
                }
            }
        }
        self.mass += mass;
        self.border();
        self.measure();
    }
    fn border(&mut self) {
        let l = self.vox;
        for z in 0..BN {
            for y in 0..BN {
                for x in 0..BN {
                    if x < 2 || y < 2 || z < 2 || x > BN - 3 || y > BN - 3 || z > BN - 3 {
                        let a = (z * BN + y) * BN + x;
                        self.phi[a] = self.phi[a].max(l);
                    }
                }
            }
        }
    }
    pub fn volume(&self) -> f32 {
        let iv = 1.0 / self.vox;
        self.phi
            .iter()
            .map(|p| clamp(0.5 - p * iv, 0.0, 1.0))
            .sum::<f32>()
            * self.vox.powi(3)
    }
    pub fn measure(&mut self) {
        self.r = (self.volume() * 0.238732).dcbrt();
    }
    /// Pat the ball: bumps under the palm (direction `n`) are pressed towards the ball's own
    /// mean sphere and the skin is smoothed. Volume lost becomes density.
    pub fn pat(&mut self, n: V3, amount: f32, spread: f32) {
        let v0 = self.volume();
        let r = (v0 * 0.238732).dcbrt();
        self.tmp.copy_from_slice(&self.phi);
        for z in 1..BN - 1 {
            for y in 1..BN - 1 {
                for x in 1..BN - 1 {
                    let a = (z * BN + y) * BN + x;
                    let c = self.tmp[a];
                    if c.abs() > 4.0 * self.vox {
                        continue;
                    }
                    let p = self.pos(x, y, z);
                    let l = p.len().max(1e-5);
                    let w = smooth(-spread, 1.0, p.dot(n) / l) * amount;
                    let t = &self.tmp;
                    let av = (t[a - 1]
                        + t[a + 1]
                        + t[a - BN]
                        + t[a + BN]
                        + t[a - BN * BN]
                        + t[a + BN * BN])
                        / 6.0;
                    let sph = l - r;
                    self.phi[a] = lerp(lerp(c, av, (w * 1.5).min(1.0)), sph, w * 0.62);
                }
            }
        }
        self.pack = (self.pack + amount * 0.16).min(1.0);
        self.border();
        self.measure();
    }
    /// Samples within `m` of the box that holds a and b.
    fn span(&self, a: V3, b: V3, m: f32) -> ([usize; 3], [usize; 3]) {
        let o = (BN as f32 - 1.0) * 0.5;
        let f = |p: f32, q: f32| {
            let (l, h) = (p.min(q) - m, p.max(q) + m);
            (
                clamp(l / self.vox + o, 0.0, BN as f32) as usize,
                clamp(h / self.vox + o + 2.0, 0.0, BN as f32) as usize,
            )
        };
        let (x, y, z) = (f(a.x, b.x), f(a.y, b.y), f(a.z, b.z));
        ([x.0, y.0, z.0], [x.1, y.1, z.1])
    }
    /// The mark of a finger a-b of radius r pressed into the ball, with the sand it pushed aside.
    pub fn grip(&mut self, a: V3, b: V3, r: f32) {
        let ab = b - a;
        let l2 = ab.dot(ab).max(1e-9);
        let (lo, hi) = self.span(a, b, r + 0.016);
        for z in lo[2]..hi[2] {
            for y in lo[1]..hi[1] {
                for x in lo[0]..hi[0] {
                    let k = (z * BN + y) * BN + x;
                    let c = self.phi[k];
                    if c.abs() > 5.0 * self.vox {
                        continue;
                    }
                    let p = self.pos(x, y, z);
                    let t = clamp((p - a).dot(ab) / l2, 0.0, 1.0);
                    let d = (p - (a + ab * t)).len() - r;
                    let rim = 0.0016 * (-(d - 0.004) * (d - 0.004) / 1.6e-5).dexp();
                    self.phi[k] = -smin(-(c - rim), d, 0.0035);
                }
            }
        }
        self.border();
        self.measure();
    }
    /// Move the sand so its centroid sits at the grid centre. Returns the shift applied.
    pub fn recenter(&mut self) -> V3 {
        let (mut c, mut w) = (v3(0.0, 0.0, 0.0), 0.0);
        for z in 0..BN {
            for y in 0..BN {
                for x in 0..BN {
                    let o = clamp(0.5 - self.phi[(z * BN + y) * BN + x] / self.vox, 0.0, 1.0);
                    if o > 0.0 {
                        c += self.pos(x, y, z) * o;
                        w += o;
                    }
                }
            }
        }
        if w < 1.0 {
            return v3(0.0, 0.0, 0.0);
        }
        c = c * (1.0 / w);
        self.resample(self.vox, c);
        c
    }
    /// Rebuild on a grid with another voxel size, looking at `c` (old frame) as the new centre.
    pub fn resample(&mut self, vox: f32, c: V3) {
        let mut t = std::mem::take(&mut self.tmp);
        let old = self.vox;
        for z in 0..BN {
            for y in 0..BN {
                for x in 0..BN {
                    let o = (BN as f32 - 1.0) * 0.5;
                    let p = v3(
                        (x as f32 - o) * vox,
                        (y as f32 - o) * vox,
                        (z as f32 - o) * vox,
                    ) + c;
                    t[(z * BN + y) * BN + x] = self.sample(p);
                }
            }
        }
        std::mem::swap(&mut self.phi, &mut t);
        self.tmp = t;
        self.vox = vox;
        let _ = old;
        self.border();
        self.measure();
    }
    /// Mesh the ball, optionally joined live with a lump that is being pressed into it.
    pub fn empty() -> Ball {
        Ball {
            phi: vec![],
            tmp: vec![],
            vox: 0.01,
            mass: 0.0,
            r: 0.0,
            pack: 0.0,
            mesh: Mesh::default(),
        }
    }
    pub fn scale(&mut self, k: f32) {
        self.phi.iter_mut().for_each(|p| *p *= k);
        self.vox *= k;
        self.r *= k;
    }
    /// Smooth-union of another ball's field, placed at `c`, turned by `q` and squashed by `sq`
    /// (its own x and y times sq.x, z times sq.y), written to `tmp`. Only voxels that ball can reach are visited.
    pub fn join(&mut self, o: &Ball, c: V3, q: Q, sq: (f32, f32), k: f32) {
        self.tmp.copy_from_slice(&self.phi);
        let h = (o.r * 2.1).min(o.half());
        let hs = v3(h * sq.0, h * sq.0, h * sq.1);
        let (ex, ey, ez) = (
            qrot(q, v3(hs.x, 0.0, 0.0)),
            qrot(q, v3(0.0, hs.y, 0.0)),
            qrot(q, v3(0.0, 0.0, hs.z)),
        );
        let e = [
            ex.x.abs() + ey.x.abs() + ez.x.abs(),
            ex.y.abs() + ey.y.abs() + ez.y.abs(),
            ex.z.abs() + ey.z.abs() + ez.z.abs(),
        ];
        let (mid, c3) = ((BN as f32 - 1.0) * 0.5, [c.x, c.y, c.z]);
        let lo =
            |i: usize| clamp(((c3[i] - e[i]) / self.vox + mid).floor(), 0.0, BN as f32) as usize;
        let hi = |i: usize| {
            clamp(
                ((c3[i] + e[i]) / self.vox + mid).ceil() + 1.0,
                0.0,
                BN as f32,
            ) as usize
        };
        let (qi, g) = (qconj(q), sq.0.min(sq.1));
        for z in lo(2)..hi(2) {
            for y in lo(1)..hi(1) {
                for x in lo(0)..hi(0) {
                    let l = qrot(qi, self.pos(x, y, z) - c);
                    let l = v3(l.x / sq.0, l.y / sq.0, l.z / sq.1);
                    if l.x.abs() > h || l.y.abs() > h || l.z.abs() > h {
                        continue;
                    }
                    let a = (z * BN + y) * BN + x;
                    self.tmp[a] = smin(self.phi[a], o.sample(l) * g, k);
                }
            }
        }
        self.rim();
    }
    fn rim(&mut self) {
        std::mem::swap(&mut self.phi, &mut self.tmp);
        self.border();
        std::mem::swap(&mut self.phi, &mut self.tmp);
    }
    /// Mesh the ball, optionally joined live with a lump that is being pressed into it.
    /// Take the joined field of the last `join` as the ball's own.
    pub fn keep(&mut self, mass: f32) {
        std::mem::swap(&mut self.phi, &mut self.tmp);
        self.mass += mass;
        self.measure();
    }
    pub fn remesh_joined(&mut self, scratch: &mut Vec<u32>) {
        let o = (BN as f32 - 1.0) * 0.5 * self.vox;
        surface_nets(
            &self.tmp,
            [BN; 3],
            self.vox,
            v3(-o, -o, -o),
            [1; 3],
            [BN - 2; 3],
            scratch,
            &mut self.mesh,
        );
    }
    pub fn remesh(&mut self, extra: Option<(&Blob, f32)>, scratch: &mut Vec<u32>) {
        let o = (BN as f32 - 1.0) * 0.5 * self.vox;
        let org = v3(-o, -o, -o);
        let (lo, hi) = ([1; 3], [BN - 2; 3]);
        let mut m = std::mem::take(&mut self.mesh);
        if let Some((b, k)) = extra {
            for z in 0..BN {
                for y in 0..BN {
                    for x in 0..BN {
                        let a = (z * BN + y) * BN + x;
                        let edge =
                            x < 2 || y < 2 || z < 2 || x > BN - 3 || y > BN - 3 || z > BN - 3;
                        let v = smin(self.phi[a], b.sd(self.pos(x, y, z)), k);
                        self.tmp[a] = if edge { v.max(self.vox) } else { v };
                    }
                }
            }
            surface_nets(&self.tmp, [BN; 3], self.vox, org, lo, hi, scratch, &mut m);
        } else {
            surface_nets(&self.phi, [BN; 3], self.vox, org, lo, hi, scratch, &mut m);
        }
        self.mesh = m;
    }
}

pub const B: usize = 16;
pub const B3: usize = B * B * B;
pub const VOX: f32 = 0.0095; // bucket towers and walls
pub const FINE: f32 = 0.0035; // drips
#[derive(Debug)]
pub struct Brick {
    pub key: (i32, i32, i32),
    pub phi: Vec<f32>,
    pub dirty: bool,
    pub s: f32,                 // saturation when it was built, then as it dries or soaks
    tops: Vec<(u32, f32, f32)>, // water cell, sum and count of column tops, until the sand changes
    fresh: bool,
    pub soak: f32, // how lately a wave ran over it, 0..1: wet through, it slumps and rounds
}
impl Brick {
    fn touch(&mut self) {
        self.dirty = true;
        self.fresh = false;
    }
}
/// Castles, walls, towers: sparse bricks of 16^3 voxels, each with its own moisture.
#[derive(Debug)]
pub struct World {
    pub bricks: Vec<Brick>,
    pub map: HashMap<(i32, i32, i32), usize>,
    pub apron: Vec<f32>,
    pub scratch: Vec<u32>,
    pub mesh: Mesh,
    pub mesh_id: i32,
    pub rho: f32,
    pub vox: f32,
    pub far: f32,
    next: usize,
}
impl World {
    pub fn new(vox: f32) -> World {
        World {
            bricks: vec![],
            map: HashMap::new(),
            apron: vec![],
            scratch: vec![],
            mesh: Mesh::default(),
            mesh_id: -1,
            rho: 1650.0,
            vox,
            far: vox * 4.0,
            next: 0,
        }
    }
    #[inline(always)]
    pub fn get(&self, x: i32, y: i32, z: i32) -> f32 {
        let far = self.far;
        let key = (
            x.div_euclid(B as i32),
            y.div_euclid(B as i32),
            z.div_euclid(B as i32),
        );
        match self.map.get(&key) {
            Some(&b) => {
                self.bricks[b].phi[(z.rem_euclid(B as i32) as usize * B
                    + y.rem_euclid(B as i32) as usize)
                    * B
                    + x.rem_euclid(B as i32) as usize]
            }
            None => far,
        }
    }
    pub fn sample(&self, p: V3) -> f32 {
        let vox = self.vox;
        let far = self.far;
        if self.bricks.is_empty() {
            return far;
        }
        let g = p * (1.0 / vox);
        let (fx, fy, fz) = (g.x.floor(), g.y.floor(), g.z.floor());
        let (i, j, k) = (fx as i32, fy as i32, fz as i32);
        let bk = (
            i.div_euclid(B as i32),
            j.div_euclid(B as i32),
            k.div_euclid(B as i32),
        );
        let (u, v, w) = (g.x - fx, g.y - fy, g.z - fz);
        let (ri, rj, rk) = (
            i.rem_euclid(B as i32) as usize,
            j.rem_euclid(B as i32) as usize,
            k.rem_euclid(B as i32) as usize,
        );
        if ri < B - 1 && rj < B - 1 && rk < B - 1 {
            // common case: all eight samples in one brick
            return match self.map.get(&bk) {
                None => far,
                Some(&b) => {
                    let q = &self.bricks[b].phi;
                    let a = (rk * B + rj) * B + ri;
                    let l = |a: usize| {
                        lerp(lerp(q[a], q[a + 1], u), lerp(q[a + B], q[a + B + 1], u), v)
                    };
                    lerp(l(a), l(a + B * B), w)
                }
            };
        }
        let l = |dk: i32| {
            lerp(
                lerp(self.get(i, j, k + dk), self.get(i + 1, j, k + dk), u),
                lerp(
                    self.get(i, j + 1, k + dk),
                    self.get(i + 1, j + 1, k + dk),
                    u,
                ),
                v,
            )
        };
        lerp(l(0), l(1), w)
    }
    pub fn grad(&self, p: V3) -> V3 {
        let vox = self.vox;
        let e = vox;
        v3(
            self.sample(p + v3(e, 0.0, 0.0)) - self.sample(p - v3(e, 0.0, 0.0)),
            self.sample(p + v3(0.0, e, 0.0)) - self.sample(p - v3(0.0, e, 0.0)),
            self.sample(p + v3(0.0, 0.0, e)) - self.sample(p - v3(0.0, 0.0, e)),
        )
        .norm()
    }
    /// Apply `f(position, old phi) -> new phi` in a box, creating bricks when `grow`.
    pub fn edit<F: Fn(V3, f32) -> f32>(&mut self, lo: V3, hi: V3, grow: bool, f: F) -> f32 {
        let vox = self.vox;
        let far = self.far;
        let g = |a: f32| (a / vox).floor() as i32;
        let (l, h) = (
            [g(lo.x), g(lo.y), g(lo.z)],
            [g(hi.x) + 1, g(hi.y) + 1, g(hi.z) + 1],
        );
        let b = B as i32;
        let mut dv = 0.0;
        let iv = 1.0 / vox;
        for bz in l[2].div_euclid(b)..=h[2].div_euclid(b) {
            for by in l[1].div_euclid(b)..=h[1].div_euclid(b) {
                for bx in l[0].div_euclid(b)..=h[0].div_euclid(b) {
                    let key = (bx, by, bz);
                    let id = match self.map.get(&key) {
                        Some(&i) => i,
                        None if grow => {
                            self.bricks.push(Brick {
                                key,
                                phi: vec![far; B3],
                                dirty: true,
                                s: 0.4,
                                soak: 0.0,
                                tops: vec![],
                                fresh: false,
                            });
                            self.map.insert(key, self.bricks.len() - 1);
                            self.bricks.len() - 1
                        }
                        None => continue,
                    };
                    let br = &mut self.bricks[id];
                    let mut hit = false;
                    for k in 0..B as i32 {
                        let wz = bz * b + k;
                        if wz < l[2] || wz > h[2] {
                            continue;
                        }
                        for j in 0..B as i32 {
                            let wy = by * b + j;
                            if wy < l[1] || wy > h[1] {
                                continue;
                            }
                            for i in 0..B as i32 {
                                let wx = bx * b + i;
                                if wx < l[0] || wx > h[0] {
                                    continue;
                                }
                                let a = ((k as usize) * B + j as usize) * B + i as usize;
                                let o = br.phi[a];
                                let n = clamp(
                                    f(v3(wx as f32 * vox, wy as f32 * vox, wz as f32 * vox), o),
                                    -far,
                                    far,
                                );
                                if n != o {
                                    dv += clamp(0.5 - n * iv, 0.0, 1.0)
                                        - clamp(0.5 - o * iv, 0.0, 1.0);
                                    br.phi[a] = n;
                                    hit = true;
                                }
                            }
                        }
                    }
                    if hit {
                        br.touch();
                        // the apron of the lower neighbours reads our samples
                        for (dx, dy, dz) in [
                            (-1, 0, 0),
                            (0, -1, 0),
                            (0, 0, -1),
                            (-1, -1, 0),
                            (-1, 0, -1),
                            (0, -1, -1),
                            (-1, -1, -1),
                            (1, 0, 0),
                            (0, 1, 0),
                            (0, 0, 1),
                        ] {
                            if let Some(&q) = self.map.get(&(bx + dx, by + dy, bz + dz)) {
                                self.bricks[q].touch();
                            }
                        }
                    }
                }
            }
        }
        dv * vox * vox * vox
    }
    /// Returns kg added.
    pub fn add(&mut self, b: &Blob, k: f32, s: f32) -> f32 {
        let far = self.far;
        let r = b.r.x.max(b.r.y).max(b.r.z) * 1.35 + k + far * 0.5;
        let e = v3(r, r, r);
        let v = self.edit(b.c - e, b.c + e, true, |p, o| smin(o, b.sd(p), k));
        self.damp(b.c, r, s);
        v * self.rho
    }
    pub fn add_solid(&mut self, b: &Solid, k: f32, s: f32) -> f32 {
        let far = self.far;
        let r = b.radius() + k + far * 0.5;
        let (x, z) = b.reach();
        let m = k + far * 0.8;
        let v = self.edit(
            b.c - v3(x + m, 0.05, z + m),
            b.c + v3(x + m, b.h + 0.10, z + m),
            true,
            |p, o| smin(o, b.sd(p), k),
        );
        self.damp(b.c + v3(0.0, b.h * 0.5, 0.0), r, s);
        v * self.rho
    }
    pub fn sub_solid(&mut self, b: &Solid, k: f32) -> f32 {
        let vox = self.vox;
        let (x, z) = b.reach();
        let m = k + vox * 3.0;
        -self.edit(
            b.c - v3(x + m, 0.05, z + m),
            b.c + v3(x + m, b.h + 0.10, z + m),
            false,
            |p, o| -smin(-o, b.sd(p), k),
        ) * self.rho
    }
    /// Blend the moisture of the bricks near a new piece towards that of the piece.
    fn damp(&mut self, c: V3, r: f32, s: f32) {
        let vox = self.vox;
        let w = B as f32 * vox;
        for b in self.bricks.iter_mut() {
            let q = v3(
                (b.key.0 as f32 + 0.5) * w,
                (b.key.1 as f32 + 0.5) * w,
                (b.key.2 as f32 + 0.5) * w,
            ) - c;
            if q.len() < r + w * 0.6 {
                b.s = lerp(b.s, s, 0.6);
            }
        }
    }
    fn brick_s(&self, p: V3) -> f32 {
        let vox = self.vox;
        let w = B as f32 * vox;
        let g = p * (1.0 / w) - v3(0.5, 0.5, 0.5);
        let (fx, fy, fz) = (g.x.floor(), g.y.floor(), g.z.floor());
        let (mut a, mut n) = (0.0, 1e-4);
        for k in 0..8 {
            let (i, j, l) = (k & 1, (k >> 1) & 1, (k >> 2) & 1);
            let t = |f: f32, o: f32, b: i32| if b == 1 { f - o } else { 1.0 - f + o };
            let m = t(g.x, fx, i) * t(g.y, fy, j) * t(g.z, fz, l);
            if let Some(&b) = self.map.get(&(fx as i32 + i, fy as i32 + j, fz as i32 + l)) {
                a += m * self.bricks[b].s;
                n += m;
            }
        }
        a / n
    }
    /// Copy a brick with `lo` samples of skirt below and `hi` above, row by row.
    fn gather(&self, key: (i32, i32, i32), lo: usize, hi: usize, ap: &mut Vec<f32>) {
        let d = B + lo + hi;
        ap.clear();
        ap.resize(d * d * d, self.far);
        for c in -1..=1i32 {
            for b in -1..=1i32 {
                for a in -1..=1i32 {
                    let Some(&q) = self.map.get(&(key.0 + a, key.1 + b, key.2 + c)) else {
                        continue;
                    };
                    // where the neighbour's samples fall in the copy
                    let r = |o: i32| {
                        let at = o * B as i32 + lo as i32;
                        (
                            at.max(0) as usize,
                            ((at + B as i32).max(0) as usize).min(d),
                            at,
                        )
                    };
                    let ((x0, x1, ax), (y0, y1, ay), (z0, z1, az)) = (r(a), r(b), r(c));
                    if x0 >= x1 {
                        continue;
                    }
                    let phi = &self.bricks[q].phi;
                    for z in z0..z1 {
                        for y in y0..y1 {
                            let f = ((z as i32 - az) as usize * B + (y as i32 - ay) as usize) * B;
                            let t = (z * d + y) * d;
                            ap[t + x0..t + x1].copy_from_slice(
                                &phi[f + (x0 as i32 - ax) as usize..f + (x1 as i32 - ax) as usize],
                            );
                        }
                    }
                }
            }
        }
    }
    /// Waves at a wall. `w(x, z)` gives the water surface (or -9) and the square of its speed.
    /// Three things happen, all by removal, all booked: a notch is cut at the waterline, water that
    /// ran up the face drains back in runnels, and sand that is wet through rounds off and melts.
    /// Removed sand is reported by place. Each call does every `parts`-th brick, so the work is even.
    pub fn erode<F: Fn(f32, f32) -> (f32, f32)>(
        &mut self,
        dt: f32,
        part: usize,
        parts: usize,
        w: F,
    ) -> Vec<(f32, f32, f32)> {
        let mut out = vec![];
        let vox = self.vox;
        let bw = B as f32 * vox;
        let iv = 1.0 / vox;
        let mut wake = vec![];
        let mut ap = vec![];
        const D: usize = B + 2;
        let look = 0.105; // the grid holds no water inside the wall, so look one cell around
        for id in (part..self.bricks.len()).step_by(parts) {
            let key = self.bricks[id].key;
            let o = v3(key.0 as f32 * bw, key.1 as f32 * bw, key.2 as f32 * bw);
            let br = &mut self.bricks[id];
            br.soak *= 1.0 - (dt / 5.0).min(1.0);
            // water on a coarse lattice under this brick decides whether to look closer
            let m = 4usize;
            let mut wl = [(-9.0f32, 0.0f32); 25];
            let mut top = -9.0f32;
            let mut rush = 0.0f32;
            for k in 0..=m {
                for i in 0..=m {
                    let (x, z) = (
                        o.x + i as f32 * bw / m as f32,
                        o.z + k as f32 * bw / m as f32,
                    );
                    let mut q = w(x, z);
                    for (a, b) in [(look, 0.0), (-look, 0.0), (0.0, look), (0.0, -look)] {
                        let r = w(x + a, z + b);
                        q = (q.0.max(r.0), q.1.max(r.1));
                    }
                    wl[k * (m + 1) + i] = q;
                    top = top.max(q.0 + 0.05 * q.1.min(2.0) + 0.012);
                    rush = rush.max(q.1);
                }
            }
            let wetted = top >= o.y - 0.02;
            if wetted {
                let f = smooth(o.y - 0.02, o.y + bw * 0.7, top);
                // still water only seeps in; a wave drives it in
                br.soak =
                    (br.soak + dt * (0.03 + 2.4 * smooth(0.02, 0.6, rush)) * f).min(f.max(br.soak));
                br.s = lerp(br.s, 1.0, (dt * 0.6).min(1.0) * f);
            }
            let melt = br.soak;
            if !wetted && melt < 0.04 {
                continue;
            }
            self.gather(key, 1, 1, &mut ap);
            let br = &mut self.bricks[id];
            let mut dv = 0.0;
            for k in 0..B {
                for i in 0..B {
                    let (x, z) = (o.x + i as f32 * vox, o.z + k as f32 * vox);
                    let (u, v) = (
                        i as f32 * m as f32 / B as f32,
                        k as f32 * m as f32 / B as f32,
                    );
                    let (a, b) = (u as usize, v as usize);
                    let mut q = (-9.0f32, 0.0f32);
                    for n in [
                        b * (m + 1) + a,
                        b * (m + 1) + a + 1,
                        (b + 1) * (m + 1) + a,
                        (b + 1) * (m + 1) + a + 1,
                    ] {
                        q = (q.0.max(wl[n].0), q.1.max(wl[n].1));
                    }
                    let run = 0.05 * q.1.min(2.0) + 0.008; // how far a wave this fast climbs the face
                    // runnels: strength that varies round the wall and hardly at all up it
                    let rill = vn3(v3(x * 27.0, 3.0, z * 27.0)) * 0.6
                        + vn3(v3(x * 71.0, 9.0, z * 71.0)) * 0.4;
                    for j in 0..B {
                        let c = (k * B + j) * B + i;
                        let mut p = br.phi[c];
                        if p > 1.5 * vox {
                            continue;
                        }
                        let a = ((k + 1) * D + j + 1) * D + i + 1;
                        if p < -0.75 * vox {
                            // deep sand counts only once its cover is gone
                            let bare = ap[a - 1]
                                .max(ap[a + 1])
                                .max(ap[a - D])
                                .max(ap[a + D])
                                .max(ap[a - D * D])
                                .max(ap[a + D * D]);
                            if bare <= 0.0 {
                                continue;
                            }
                            p = -0.75 * vox;
                        }
                        let y = o.y + j as f32 * vox;
                        let h = y - q.0;
                        let mut r = 0.0;
                        if h < run + 0.03 {
                            // fastest at the waterline, where every wave wets it and pulls: walls are undercut
                            let l = (h + 0.012) / 0.022;
                            let sub = smooth(0.022, -0.004, h) * (0.34 + 1.9 * (-l * l).dexp());
                            let grit = 0.55
                                + 0.9
                                    * h3(
                                        (x * 23.0).floor() as i32,
                                        (y * 40.0).floor() as i32,
                                        (z * 23.0).floor() as i32,
                                    );
                            r += sub * grit * (0.00025 + 0.0030 * q.1);
                            // the sheet that ran up comes down in threads
                            r += smooth(run + 0.03, run * 0.3, h)
                                * (0.35 + 1.5 * rill).max(0.0)
                                * 0.0010
                                * q.1.min(1.5);
                        }
                        if melt > 0.0 {
                            let lap = (ap[a - 1]
                                + ap[a + 1]
                                + ap[a - D]
                                + ap[a + D]
                                + ap[a - D * D]
                                + ap[a + D * D])
                                / 6.0
                                - ap[a];
                            // a corner loses sand, a hollow does not gain any
                            r += (lap * iv * iv * 6.0).max(0.0)
                                * 0.9e-5
                                * melt
                                * (0.7 + 0.6 * rill).max(0.1);
                        }
                        if r <= 0.0 {
                            continue;
                        }
                        let np = p + dt * r;
                        dv += clamp(0.5 - p * iv, 0.0, 1.0) - clamp(0.5 - np * iv, 0.0, 1.0);
                        br.phi[c] = np;
                    }
                }
            }
            if dv > 0.0 {
                br.touch();
                out.push((
                    o.x + bw * 0.5,
                    o.z + bw * 0.5,
                    dv * vox * vox * vox * self.rho,
                ));
                wake.push(key);
            }
        }
        for (x, y, z) in wake {
            for (a, b, c) in [
                (-1, 0, 0),
                (0, -1, 0),
                (0, 0, -1),
                (1, 0, 0),
                (0, 1, 0),
                (0, 0, 1),
            ] {
                if let Some(&q) = self.map.get(&(x + a, y + b, z + c)) {
                    self.bricks[q].touch();
                }
            }
        }
        out
    }
    /// Drying in air, a little each call.
    pub fn dry(&mut self, dt: f32, part: usize, parts: usize) {
        for b in self.bricks.iter_mut().skip(part).step_by(parts) {
            // full pores let go of their water in seconds, the last of it only leaves by drying
            let n = b.s * (1.0 - dt / 420.0) - dt * 0.16 * (b.s - 0.62).max(0.0);
            if (n * 40.0) as i32 != (b.s * 40.0) as i32 {
                b.dirty = true;
            }
            b.s = n.max(0.08);
        }
    }
    /// Column tops summed per water cell: f(cell, sum, count). Bricks that did not change answer from memory.
    pub fn tops<C: Fn(f32, f32) -> usize, F: FnMut(usize, f32, f32)>(&mut self, cell: C, mut f: F) {
        let vox = self.vox;
        for br in self.bricks.iter_mut() {
            if !br.fresh {
                br.fresh = true;
                br.tops.clear();
                let b = B as i32;
                for k in 0..B {
                    for i in 0..B {
                        let Some(j) = (0..B).rev().find(|j| br.phi[(k * B + j) * B + i] < 0.0)
                        else {
                            continue;
                        };
                        let c = cell(
                            (br.key.0 * b + i as i32) as f32 * vox,
                            (br.key.2 * b + k as i32) as f32 * vox,
                        ) as u32;
                        let y = (br.key.1 * b + j as i32) as f32 * vox;
                        match br.tops.iter_mut().rev().find(|e| e.0 == c) {
                            Some(e) => {
                                e.1 += y;
                                e.2 += 1.0;
                            }
                            None => br.tops.push((c, y, 1.0)),
                        }
                    }
                }
            }
            for &(c, y, n) in &br.tops {
                f(c as usize, y, n);
            }
        }
    }
    /// Column tops for the water model: f(x, z, top) for every solid column.
    pub fn columns<F: FnMut(f32, f32, f32)>(&self, mut f: F) {
        let vox = self.vox;
        let bw = B as f32 * vox;
        for br in &self.bricks {
            for k in 0..B {
                for i in 0..B {
                    for j in (0..B).rev() {
                        if br.phi[(k * B + j) * B + i] < 0.0 {
                            f(
                                br.key.0 as f32 * bw + i as f32 * vox,
                                br.key.2 as f32 * bw + k as f32 * vox,
                                br.key.1 as f32 * bw + j as f32 * vox,
                            );
                            break;
                        }
                    }
                }
            }
        }
    }
    /// Returns kg removed.
    pub fn sub(&mut self, b: &Blob, k: f32) -> f32 {
        let r = b.r.x.max(b.r.y).max(b.r.z) * 1.35 + k;
        let e = v3(r, r, r);
        -self.edit(b.c - e, b.c + e, false, |p, o| -smin(-o, b.sd(p), k)) * self.rho
    }
    pub fn stamp_ball(&mut self, ball: &Ball, pos: V3, q: Q, k: f32, s: f32) -> f32 {
        let vox = self.vox;
        let r = ball.half() + k + vox;
        let e = v3(r, r, r);
        let qi = qconj(q);
        let v = self.edit(pos - e, pos + e, true, |p, o| {
            let l = qrot(qi, p - pos);
            smin(o, ball.sample(l), k)
        });
        self.damp(pos, r, s);
        v * self.rho
    }
    /// Pad with a mitten: smooth the field near `c`, pushing bumps in and filling hollows.
    pub fn pad(&mut self, c: V3, r: f32, amount: f32) {
        let vox = self.vox;
        let e = v3(r, r, r);
        let g = |a: f32| (a / vox).floor() as i32;
        let (lo, hi) = (c - e, c + e);
        let (l, h) = (
            [g(lo.x) - 1, g(lo.y) - 1, g(lo.z) - 1],
            [g(hi.x) + 2, g(hi.y) + 2, g(hi.z) + 2],
        );
        let d = [
            (h[0] - l[0] + 1) as usize,
            (h[1] - l[1] + 1) as usize,
            (h[2] - l[2] + 1) as usize,
        ];
        let mut t = vec![0.0f32; d[0] * d[1] * d[2]];
        for z in 0..d[2] {
            for y in 0..d[1] {
                for x in 0..d[0] {
                    t[(z * d[1] + y) * d[0] + x] =
                        self.get(l[0] + x as i32, l[1] + y as i32, l[2] + z as i32);
                }
            }
        }
        self.edit(lo, hi, false, |p, o| {
            let q = (p - c).len() / r;
            if q >= 1.0 {
                return o;
            }
            let (x, y, z) = (
                ((p.x / vox).round() as i32 - l[0]) as usize,
                ((p.y / vox).round() as i32 - l[1]) as usize,
                ((p.z / vox).round() as i32 - l[2]) as usize,
            );
            if x < 1 || y < 1 || z < 1 || x + 1 >= d[0] || y + 1 >= d[1] || z + 1 >= d[2] {
                return o;
            }
            let a = (z * d[1] + y) * d[0] + x;
            let s = d[0] * d[1];
            let mut av = 0.0;
            for (dz, dy) in [(0i32, 0i32), (0, 1), (0, -1), (1, 0), (-1, 0)] {
                let b = (a as i32 + dz * s as i32 + dy * d[0] as i32) as usize;
                av += t[b - 1] + t[b] + t[b + 1];
            }
            lerp(o, av / 15.0, amount * (1.0 - q * q))
        });
    }
    /// Pop one dirty brick into `mesh`. Returns its id or -1.
    pub fn next_mesh(&mut self) -> i32 {
        let vox = self.vox;
        let far = self.far;
        // take turns, so that sand which changes all the time cannot starve the rest
        let n = self.bricks.len();
        let Some(id) = (0..n)
            .map(|q| (q + self.next) % n)
            .find(|&q| self.bricks[q].dirty)
        else {
            self.mesh_id = -1;
            return -1;
        };
        self.next = id + 1;
        self.bricks[id].dirty = false;
        let (bx, by, bz) = self.bricks[id].key;
        let b = B as i32;
        // two-sample skirt below, three above, so normals match across bricks
        let d = B + 5;
        let mut ap = std::mem::take(&mut self.apron);
        ap.resize(d * d * d, far);
        self.gather((bx, by, bz), 2, 3, &mut ap);
        let org = v3(
            (bx * b - 2) as f32 * vox,
            (by * b - 2) as f32 * vox,
            (bz * b - 2) as f32 * vox,
        );
        let mut m = std::mem::take(&mut self.mesh);
        surface_nets(
            &ap,
            [d; 3],
            vox,
            org,
            [1; 3],
            [B + 2; 3],
            &mut self.scratch,
            &mut m,
        );
        for v in m.v.chunks_mut(8) {
            v[7] = self.brick_s(v3(v[0], v[1], v[2]));
        }
        self.mesh = m;
        self.apron = ap;
        self.mesh_id = id as i32;
        id as i32
    }
    /// Find sand near `c` that nothing carries: cut off from the ground, or hanging further than
    /// `reach` voxels out from what stands below it. Each loose voxel cluster is
    /// removed and returned as (centre, radius, kg) samples to hand to the chunk solver.
    pub fn detach<G: Fn(f32, f32) -> f32>(
        &mut self,
        c: V3,
        r: f32,
        reach: u8,
        weak: bool,
        ground: G,
    ) -> Vec<(V3, f32, f32)> {
        let vox = self.vox;
        let g = |a: f32| (a / vox).floor() as i32;
        let bi = B as i32;
        let (mut y0, mut y1) = (g(c.y + r), g(c.y - r));
        for br in &self.bricks {
            y0 = y0.min(br.key.1 * bi);
            y1 = y1.max(br.key.1 * bi + bi);
        }
        y0 = y0.max(g(c.y - r));
        y1 = y1.min(g(c.y + r));
        if y1 <= y0 {
            return vec![];
        }
        let l = [g(c.x - r), y0, g(c.z - r)];
        let n = ((2.0 * r / vox).ceil() as usize + 1).min(140);
        let ny = ((y1 - y0) as usize + 1).min(200);
        let mut st = vec![0u8; n * ny * n]; // 1 solid, 2 supported
        let mut any = false;
        for br in &self.bricks {
            let o = [
                br.key.0 * B as i32 - l[0],
                br.key.1 * B as i32 - l[1],
                br.key.2 * B as i32 - l[2],
            ];
            if o[0] >= n as i32
                || o[2] >= n as i32
                || o[1] >= ny as i32
                || o.iter().any(|&q| q + B as i32 <= 0)
            {
                continue;
            }
            for (a, p) in br.phi.iter().enumerate() {
                if *p < 0.0 {
                    let (x, y, z) = (
                        o[0] + (a % B) as i32,
                        o[1] + ((a / B) % B) as i32,
                        o[2] + (a / B / B) as i32,
                    );
                    if x >= 0 && y >= 0 && z >= 0 && x < n as i32 && y < ny as i32 && z < n as i32 {
                        st[(z as usize * ny + y as usize) * n + x as usize] = 1;
                        any = true;
                    }
                }
            }
        }
        if !any {
            return vec![];
        }
        let mut stack: Vec<u32> = vec![];
        let mut next: Vec<u32> = vec![];
        let ix = |x: usize, y: usize, z: usize| (z * ny + y) * n + x;
        for z in 0..n {
            for x in 0..n {
                let (wx, wz) = (
                    (l[0] + x as i32) as f32 * vox,
                    (l[2] + z as i32) as f32 * vox,
                );
                let gy = ground(wx, wz);
                for y in 0..ny {
                    if st[ix(x, y, z)] == 1 {
                        let a = ix(x, y, z);
                        let wy = (l[1] + y as i32) as f32 * vox;
                        let edge =
                            x == 0 || z == 0 || y == 0 || x == n - 1 || z == n - 1 || y == ny - 1;
                        if wy < gy + vox * 0.5 || edge {
                            st[a] = 2;
                            stack.push(a as u32);
                        }
                    }
                }
            }
        }
        let mut out = vec![];
        // breadth first in sideways steps: straight up is free, sideways and down cost one
        for _ in 0..=reach {
            while let Some(a) = stack.pop() {
                let a = a as usize;
                let (x, y, z) = (a % n, (a / n) % ny, a / n / ny);
                // soaked, a neck two voxels wide is cut through: it is held, but holds nothing up
                if weak
                    && x > 0
                    && x < n - 1
                    && z > 0
                    && z < n - 1
                    && y > 0
                    && (st[a - 1] == 0
                        || st[a + 1] == 0
                        || st[a - n * ny] == 0
                        || st[a + n * ny] == 0)
                    && st[a - n] != 0
                {
                    continue;
                }
                if y < ny - 1 && st[a + n] == 1 {
                    st[a + n] = 2;
                    stack.push((a + n) as u32);
                }
                let mut go = |q: usize| {
                    if st[q] == 1 {
                        next.push(q as u32);
                    }
                };
                if x > 0 {
                    go(a - 1)
                }
                if x < n - 1 {
                    go(a + 1)
                }
                if y > 0 {
                    go(a - n)
                }
                if z > 0 {
                    go(a - n * ny)
                }
                if z < n - 1 {
                    go(a + n * ny)
                }
            }
            for q in next.drain(..) {
                if st[q as usize] == 1 {
                    st[q as usize] = 2;
                    stack.push(q);
                }
            }
        }
        // unsupported voxels: group in 3-voxel cells with jittered walls -> uneven chunks
        let mut cells: HashMap<(i32, i32, i32), (V3, f32)> = HashMap::new();
        let mut kill = vec![];
        let cell = (vox * 5.5).clamp(0.022, 0.070);
        for z in 0..n {
            for y in 0..ny {
                for x in 0..n {
                    if st[ix(x, y, z)] == 1 {
                        let p = v3(
                            (l[0] + x as i32) as f32,
                            (l[1] + y as i32) as f32,
                            (l[2] + z as i32) as f32,
                        );
                        let q = p * (vox * 14.0);
                        let w = p * vox
                            + v3(
                                vn3(q),
                                vn3(q + v3(9.0, 0.0, 0.0)),
                                vn3(q + v3(0.0, 9.0, 0.0)),
                            ) * (cell * 0.47);
                        let key = (
                            (w.x / cell).floor() as i32,
                            (w.y / (cell * 0.9)).floor() as i32,
                            (w.z / cell).floor() as i32,
                        );
                        let e = cells.entry(key).or_insert((v3(0.0, 0.0, 0.0), 0.0));
                        e.0 += p * vox;
                        e.1 += 1.0;
                        kill.push((l[0] + x as i32, l[1] + y as i32, l[2] + z as i32));
                    }
                }
            }
        }
        if kill.is_empty() {
            return out;
        }
        let v = vox.powi(3);
        let mut ks: Vec<_> = cells.into_iter().collect();
        ks.sort_by_key(|a| a.0);
        for (_, (s, w)) in ks {
            out.push((s * (1.0 / w), (w * v * 0.2387).dcbrt(), w * v * self.rho));
        }
        for (x, y, z) in kill {
            for (dx, dy, dz) in [
                (0, 0, 0),
                (1, 0, 0),
                (-1, 0, 0),
                (0, 1, 0),
                (0, -1, 0),
                (0, 0, 1),
                (0, 0, -1),
            ] {
                self.set_far(x + dx, y + dy, z + dz, dx == 0 && dy == 0 && dz == 0);
            }
        }
        out
    }
    fn set_far(&mut self, x: i32, y: i32, z: i32, force: bool) {
        let far = self.far;
        let b = B as i32;
        let key = (x.div_euclid(b), y.div_euclid(b), z.div_euclid(b));
        if let Some(&i) = self.map.get(&key) {
            let a = (z.rem_euclid(b) as usize * B + y.rem_euclid(b) as usize) * B
                + x.rem_euclid(b) as usize;
            let br = &mut self.bricks[i];
            if force || br.phi[a] > 0.0 {
                br.phi[a] = far;
                br.touch();
            }
        }
    }
    pub fn volume(&self) -> f32 {
        let vox = self.vox;
        self.bricks
            .iter()
            .map(|b| {
                b.phi
                    .iter()
                    .map(|p| clamp(0.5 - p / vox, 0.0, 1.0))
                    .sum::<f32>()
            })
            .sum::<f32>()
            * vox.powi(3)
    }
}

/// Everything built, coarse and fine, as one solid for whatever bumps into it.
#[derive(Debug)]
pub struct Walls<'a>(pub &'a World, pub &'a World);
impl Walls<'_> {
    pub fn none(&self) -> bool {
        self.0.bricks.is_empty() && self.1.bricks.is_empty()
    }
    pub fn sample(&self, p: V3) -> f32 {
        self.0.sample(p).min(self.1.sample(p))
    }
    pub fn grad(&self, p: V3) -> V3 {
        if self.0.sample(p) <= self.1.sample(p) {
            self.0.grad(p)
        } else {
            self.1.grad(p)
        }
    }
}
