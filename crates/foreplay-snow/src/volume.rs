//! Signed-distance snow: hand-sized balls on dense grids, forts and snowmen on sparse bricks.
//! Adding snow is a polynomial smooth union, digging a smooth subtraction, padding a local
//! smoothing of the field. Meshes come from surface nets.
use crate::util::*;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

/// Brick keys are three small integers; a multiply and a shift spread them well enough.
#[derive(Default, Debug)]
pub struct KeyHash(u64);
impl Hasher for KeyHash {
    fn finish(&self) -> u64 {
        self.0 ^ (self.0 >> 29)
    }
    fn write(&mut self, b: &[u8]) {
        b.iter().for_each(|&q| self.write_i32(q as i32));
    }
    fn write_i32(&mut self, q: i32) {
        self.0 = (self.0.rotate_left(21) ^ q as u32 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
}
type Keys<T> = HashMap<(i32, i32, i32), T, BuildHasherDefault<KeyHash>>;

/// One mesh, 8 floats per vertex: position, normal, cavity (curvature), density tint.
#[derive(Default, Debug, Clone)]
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

/// Snow lump: an ellipsoid roughened by noise and nicked by a few random planes, so that no two
/// handfuls or chunks look the same.
#[derive(Clone, Copy, Debug)]
pub struct Blob {
    pub c: V3,
    pub r: V3,
    pub q: Q,
    pub rough: f32,
    pub facets: f32,
    pub seed: f32,
}
/// A lump made ready for sampling: its cleaved faces and constants are worked out once, not per voxel.
#[derive(Debug)]
pub struct Shape {
    b: Blob,
    qi: Q,
    m: f32,
    ir: V3,
    ir2: V3,
    n: [V3; 7],
    e: [f32; 7],
    /// beyond this distance neither faces nor noise can bring the skin back
    far: f32,
}
impl Blob {
    pub fn shape(&self) -> Shape {
        let r = self.r;
        let m = r.x.min(r.y).min(r.z);
        let (mut n, mut e) = ([v3(0.0, 1.0, 0.0); 7], [0.0; 7]);
        if self.facets > 0.0 {
            let mut rg = Rng((self.seed * 7919.0) as u32 | 1);
            for i in 0..7 {
                n[i] = rg.dir();
                e[i] = v3(n[i].x * r.x, n[i].y * r.y, n[i].z * r.z).len()
                    * (1.0 - self.facets * (0.10 + 0.40 * rg.f()));
            }
        }
        Shape {
            b: *self,
            qi: qconj(self.q),
            m,
            ir: v3(1.0 / r.x, 1.0 / r.y, 1.0 / r.z),
            ir2: v3(1.0 / (r.x * r.x), 1.0 / (r.y * r.y), 1.0 / (r.z * r.z)),
            n,
            e,
            far: m * 1.5,
        }
    }
    pub fn sd(&self, p: V3) -> f32 {
        self.shape().sd(p)
    }
}
impl Shape {
    /// Distance without noise, and whether noise could still matter to a join `k` wide.
    #[inline(always)]
    fn smooth_sd(&self, l: V3) -> f32 {
        let k = v3(l.x * self.ir.x, l.y * self.ir.y, l.z * self.ir.z);
        let q = k.len();
        let mut d = if q > 1e-4 {
            let g = v3(l.x * self.ir2.x, l.y * self.ir2.y, l.z * self.ir2.z).len();
            q * (q - 1.0) / g.max(1e-6)
        } else {
            -self.m
        };
        if d > self.far {
            return d;
        }
        if self.b.facets > 0.0 {
            let w = self.m * 0.10;
            for i in 0..7 {
                d = -smin(-d, -(l.dot(self.n[i]) - self.e[i]), w); // smooth maximum: a cleaved face
            }
        }
        d
    }
    #[inline(always)]
    pub fn local(&self, p: V3) -> V3 {
        qrot(self.qi, p - self.b.c)
    }
    pub fn sd(&self, p: V3) -> f32 {
        let l = self.local(p);
        let d = self.smooth_sd(l);
        if d > self.far { d } else { self.rough(l, d) }
    }
    /// Smooth union with a field value `o`. The noise is left out where it cannot move the joined
    /// surface: deep in either body, or further out than `reach`.
    #[inline(always)]
    pub fn union(&self, o: f32, p: V3, reach: f32, k: f32) -> f32 {
        let l = self.local(p);
        let d = self.smooth_sd(l);
        let nz = 0.40 * self.b.rough * self.m;
        if o < d - k - nz {
            return o;
        }
        smin(
            o,
            if d > self.far || d.abs() > reach + nz {
                d
            } else {
                self.rough(l, d)
            },
            k,
        )
    }
    /// Smooth subtraction from a field value that is clamped at FAR either way.
    #[inline(always)]
    pub fn bite(&self, o: f32, p: V3, k: f32) -> f32 {
        let l = self.local(p);
        let d = self.smooth_sd(l);
        let nz = 0.40 * self.b.rough * self.m;
        if d - nz > k - o {
            return o;
        }
        if d + nz < -FAR {
            return FAR;
        }
        -smin(-o, if d > self.far { d } else { self.rough(l, d) }, k)
    }
    #[inline(always)]
    fn rough(&self, l: V3, d: f32) -> f32 {
        let (b, m) = (&self.b, self.m);
        if b.rough <= 0.0 {
            return d;
        }
        let s = 1.0 / m;
        d + b.rough
            * m
            * (0.34 * fbm3(l * (1.6 * s) + v3(b.seed, 0.0, b.seed * 1.7), 3)
                + 0.10 * vn3(l * (8.0 * s) + v3(0.0, b.seed, 0.0)))
    }
}

pub const BN: usize = 48;
#[derive(Debug)]
/// A ball in the hand or on the ground, in its own rotating frame.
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
    pub fn empty() -> Ball {
        Ball {
            phi: Vec::new(),
            tmp: Vec::new(),
            vox: 1.0,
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
        let (s, near) = (b.shape(), k + 2.0 * self.vox);
        for z in 0..BN {
            for y in 0..BN {
                for x in 0..BN {
                    let p = self.pos(x, y, z);
                    let a = (z * BN + y) * BN + x;
                    self.phi[a] = s.union(self.phi[a], p, near, k);
                }
            }
        }
        self.mass += mass;
        self.border();
        self.measure();
    }
    fn border(&mut self) {
        let l = self.vox;
        let out = |i: usize| !(2..=BN - 3).contains(&i);
        for z in 0..BN {
            for y in 0..BN {
                let row = &mut self.phi[(z * BN + y) * BN..][..BN];
                if out(z) || out(y) {
                    row.iter_mut().for_each(|p| *p = p.max(l));
                } else {
                    for x in [0, 1, BN - 2, BN - 1] {
                        row[x] = row[x].max(l);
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
    /// Move the snow so its centroid sits at the grid centre. Returns the shift applied.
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
        if c.len() < 0.3 * self.vox {
            return v3(0.0, 0.0, 0.0); // close enough: resampling would only blur the skin
        }
        self.resample(self.vox, c);
        c
    }
    /// Rebuild on a grid with another voxel size, looking at `c` (old frame) as the new centre.
    pub fn resample(&mut self, vox: f32, c: V3) {
        let mut t = std::mem::take(&mut self.tmp);
        // the new grid is parallel to the old one, so cell and weight are worked out once per axis
        let (o, m) = ((BN as f32 - 1.0) * 0.5, BN as f32 - 1.001);
        let axis = |c: f32| {
            let mut e = [(0usize, 0.0f32, 0.0f32); BN];
            for (i, e) in e.iter_mut().enumerate() {
                let g = ((i as f32 - o) * vox + c) / self.vox + o;
                let q = clamp(g, 0.0, m);
                *e = (q as usize, q - (q as usize) as f32, (g - q) * self.vox);
            }
            e
        };
        let (ax, ay, az) = (axis(c.x), axis(c.y), axis(c.z));
        for z in 0..BN {
            let (k, w, oz) = az[z];
            for y in 0..BN {
                let (j, v, oy) = ay[y];
                let a = (k * BN + j) * BN;
                let row = |a: usize| -> &[f32; BN] { self.phi[a..a + BN].try_into().unwrap() };
                let (r0, r1, r2, r3) =
                    (row(a), row(a + BN), row(a + BN * BN), row(a + BN * BN + BN));
                let mut q = [0.0f32; BN]; // the row blended across y and z, then along x
                for x in 0..BN {
                    q[x] = lerp(lerp(r0[x], r1[x], v), lerp(r2[x], r3[x], v), w);
                }
                let far = oy * oy + oz * oz;
                for x in 0..BN {
                    let (i, u, ox) = ax[x];
                    let e = far + ox * ox;
                    t[(z * BN + y) * BN + x] =
                        lerp(q[i], q[i + 1], u) + if e > 0.0 { e.sqrt() } else { 0.0 };
                }
            }
        }
        std::mem::swap(&mut self.phi, &mut t);
        self.tmp = t;
        self.vox = vox;
        self.border();
        self.measure();
    }
    /// The whole field k times larger: a handful that grows keeps its shape.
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
            let (s, near) = (b.shape(), k + 2.0 * self.vox);
            for z in 0..BN {
                for y in 0..BN {
                    for x in 0..BN {
                        let a = (z * BN + y) * BN + x;
                        let edge =
                            x < 2 || y < 2 || z < 2 || x > BN - 3 || y > BN - 3 || z > BN - 3;
                        let v = s.union(self.phi[a], self.pos(x, y, z), near, k);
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
pub const VOX: f32 = 0.03;
const FAR: f32 = 0.12;
#[derive(Debug)]
pub struct Brick {
    pub key: (i32, i32, i32),
    pub phi: Vec<f32>,
    pub dirty: bool,
    pub solid: u32,
}
#[derive(Debug)]
/// Forts, walls, snowmen: sparse 0.48 m bricks of 3 cm voxels.
pub struct World {
    pub bricks: Vec<Brick>,
    pub map: Keys<usize>,
    pub apron: Vec<f32>,
    pub scratch: Vec<u32>,
    pub mesh: Mesh,
    pub mesh_id: i32,
    pub rho: f32,
}
impl Default for World {
    fn default() -> World {
        World::new()
    }
}
impl World {
    pub fn new() -> World {
        World {
            bricks: vec![],
            map: Keys::default(),
            apron: vec![],
            scratch: vec![],
            mesh: Mesh::default(),
            mesh_id: -1,
            rho: 320.0,
        }
    }
    #[inline(always)]
    pub fn get(&self, x: i32, y: i32, z: i32) -> f32 {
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
            None => FAR,
        }
    }
    pub fn sample(&self, p: V3) -> f32 {
        if self.bricks.is_empty() {
            return FAR;
        }
        let g = p * (1.0 / VOX);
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
                None => FAR,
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
    /// Does any brick touch the box? Lets a snow bubble far from every wall skip the lookups.
    pub fn near(&self, lo: V3, hi: V3) -> bool {
        let s = B as f32 * VOX;
        self.bricks.iter().any(|b| {
            let (x, y, z) = (b.key.0 as f32 * s, b.key.1 as f32 * s, b.key.2 as f32 * s);
            x <= hi.x && x + s >= lo.x && y <= hi.y && y + s >= lo.y && z <= hi.z && z + s >= lo.z
        })
    }
    pub fn grad(&self, p: V3) -> V3 {
        let e = VOX;
        v3(
            self.sample(p + v3(e, 0.0, 0.0)) - self.sample(p - v3(e, 0.0, 0.0)),
            self.sample(p + v3(0.0, e, 0.0)) - self.sample(p - v3(0.0, e, 0.0)),
            self.sample(p + v3(0.0, 0.0, e)) - self.sample(p - v3(0.0, 0.0, e)),
        )
        .norm()
    }
    /// Apply `f(position, old phi) -> new phi` in a box, creating bricks when `grow`.
    pub fn edit<F: Fn(V3, f32) -> f32>(&mut self, lo: V3, hi: V3, grow: bool, f: F) -> f32 {
        let g = |a: f32| (a / VOX).floor() as i32;
        let (l, h) = (
            [g(lo.x), g(lo.y), g(lo.z)],
            [g(hi.x) + 1, g(hi.y) + 1, g(hi.z) + 1],
        );
        let b = B as i32;
        let mut dv = 0.0;
        let iv = 1.0 / VOX;
        for bz in l[2].div_euclid(b)..=h[2].div_euclid(b) {
            for by in l[1].div_euclid(b)..=h[1].div_euclid(b) {
                for bx in l[0].div_euclid(b)..=h[0].div_euclid(b) {
                    let key = (bx, by, bz);
                    let id = match self.map.get(&key) {
                        Some(&i) => i,
                        None if grow => {
                            self.bricks.push(Brick {
                                key,
                                phi: vec![FAR; B3],
                                dirty: true,
                                solid: 0,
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
                                    f(v3(wx as f32 * VOX, wy as f32 * VOX, wz as f32 * VOX), o),
                                    -FAR,
                                    FAR,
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
                        br.dirty = true;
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
                                self.bricks[q].dirty = true;
                            }
                        }
                    }
                }
            }
        }
        dv * VOX * VOX * VOX
    }
    /// Returns kg added.
    pub fn add(&mut self, b: &Blob, k: f32) -> f32 {
        let r = b.r.x.max(b.r.y).max(b.r.z) * 1.35 + k + FAR * 0.5;
        let e = v3(r, r, r);
        let s = b.shape();
        self.edit(b.c - e, b.c + e, true, |p, o| {
            if o <= -FAR { o } else { s.union(o, p, FAR, k) }
        }) * self.rho
    }
    /// Returns kg removed.
    pub fn sub(&mut self, b: &Blob, k: f32) -> f32 {
        let r = b.r.x.max(b.r.y).max(b.r.z) * 1.35 + k;
        let e = v3(r, r, r);
        let s = b.shape();
        -self.edit(b.c - e, b.c + e, false, |p, o| {
            if o >= FAR { o } else { s.bite(o, p, k) }
        }) * self.rho
    }
    pub fn stamp_ball(&mut self, ball: &Ball, pos: V3, q: Q, k: f32) -> f32 {
        let r = ball.half() + k + VOX;
        let e = v3(r, r, r);
        let qi = qconj(q);
        self.edit(pos - e, pos + e, true, |p, o| {
            let l = qrot(qi, p - pos);
            smin(o, ball.sample(l), k)
        }) * self.rho
    }
    /// Pad with a mitten: smooth the field near `c`, pushing bumps in and filling hollows.
    pub fn pad(&mut self, c: V3, r: f32, amount: f32) {
        let e = v3(r, r, r);
        let g = |a: f32| (a / VOX).floor() as i32;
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
                ((p.x / VOX).round() as i32 - l[0]) as usize,
                ((p.y / VOX).round() as i32 - l[1]) as usize,
                ((p.z / VOX).round() as i32 - l[2]) as usize,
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
        let Some(id) = self.bricks.iter().position(|b| b.dirty) else {
            self.mesh_id = -1;
            return -1;
        };
        self.bricks[id].dirty = false;
        let (bx, by, bz) = self.bricks[id].key;
        let b = B as i32;
        // two-sample skirt below, three above, so normals match across bricks
        let d = B + 5;
        let mut ap = std::mem::take(&mut self.apron);
        ap.resize(d * d * d, FAR);
        // copied row by row from this brick and its 26 neighbours
        let axis = |q: usize| {
            (
                (q as i32 - 2).div_euclid(b),
                (q as i32 - 2).rem_euclid(b) as usize,
            )
        };
        let near: Vec<Option<usize>> = (0..27)
            .map(|q| {
                self.map
                    .get(&(bx + q % 3 - 1, by + (q / 3) % 3 - 1, bz + q / 9 - 1))
                    .copied()
            })
            .collect();
        for z in 0..d {
            let (oz, k) = axis(z);
            for y in 0..d {
                let (oy, j) = axis(y);
                for (ox, x0, i0, n) in [(-1, 0, B - 2, 2), (0, 2, 0, B), (1, B + 2, 0, 3)] {
                    let to = &mut ap[(z * d + y) * d + x0..][..n];
                    match near[((oz + 1) * 9 + (oy + 1) * 3 + ox + 1) as usize] {
                        Some(q) => {
                            to.copy_from_slice(&self.bricks[q].phi[(k * B + j) * B + i0..][..n])
                        }
                        None => to.fill(FAR),
                    }
                }
            }
        }
        let org = v3(
            (bx * b - 2) as f32 * VOX,
            (by * b - 2) as f32 * VOX,
            (bz * b - 2) as f32 * VOX,
        );
        let mut m = std::mem::take(&mut self.mesh);
        surface_nets(
            &ap,
            [d; 3],
            VOX,
            org,
            [1; 3],
            [B + 2; 3],
            &mut self.scratch,
            &mut m,
        );
        self.mesh = m;
        self.apron = ap;
        self.mesh_id = id as i32;
        id as i32
    }
    /// Find snow near `c` that no longer connects to the ground. Each loose voxel cluster is
    /// removed and returned as (centre, radius, kg) samples to hand to the chunk solver.
    pub fn detach<G: Fn(f32, f32) -> f32>(
        &mut self,
        c: V3,
        r: f32,
        ground: G,
    ) -> Vec<(V3, f32, f32)> {
        let g = |a: f32| (a / VOX).floor() as i32;
        let l = [g(c.x - r), g(c.y - r), g(c.z - r)];
        let n = ((2.0 * r / VOX).ceil() as usize + 1).min(128);
        let mut st = vec![0u8; n * n * n]; // 1 solid, 2 supported
        let mut sol: Vec<u32> = vec![]; // the solid voxels: everything below walks this list, not the box
        for br in &self.bricks {
            let o = [
                br.key.0 * B as i32 - l[0],
                br.key.1 * B as i32 - l[1],
                br.key.2 * B as i32 - l[2],
            ];
            if o.iter().any(|&q| q >= n as i32 || q + B as i32 <= 0) {
                continue;
            }
            for (a, p) in br.phi.iter().enumerate() {
                if *p < 0.0 {
                    let (x, y, z) = (
                        o[0] + (a % B) as i32,
                        o[1] + ((a / B) % B) as i32,
                        o[2] + (a / B / B) as i32,
                    );
                    if x >= 0 && y >= 0 && z >= 0 && x < n as i32 && y < n as i32 && z < n as i32 {
                        let q = (z as usize * n + y as usize) * n + x as usize;
                        st[q] = 1;
                        sol.push(q as u32);
                    }
                }
            }
        }
        if sol.is_empty() {
            return vec![];
        }
        let mut stack: Vec<u32> = vec![];
        let mut gy = vec![f32::NAN; n * n];
        for &a in &sol {
            let a = a as usize;
            let (x, y, z) = (a % n, (a / n) % n, a / n / n);
            let q = &mut gy[z * n + x];
            if q.is_nan() {
                *q = ground(
                    (l[0] + x as i32) as f32 * VOX,
                    (l[2] + z as i32) as f32 * VOX,
                );
            }
            let edge = x == 0 || z == 0 || y == 0 || x == n - 1 || z == n - 1 || y == n - 1;
            if edge || (l[1] + y as i32) as f32 * VOX < *q + VOX * 1.5 {
                st[a] = 2;
                stack.push(a as u32);
            }
        }
        let mut out = vec![];
        while let Some(a) = stack.pop() {
            let a = a as usize;
            let (x, y, z) = (a % n, (a / n) % n, a / n / n);
            let mut go = |q: usize| {
                if st[q] == 1 {
                    st[q] = 2;
                    stack.push(q as u32);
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
            if y < n - 1 {
                go(a + n)
            }
            if z > 0 {
                go(a - n * n)
            }
            if z < n - 1 {
                go(a + n * n)
            }
        }
        // unsupported voxels: group in 3-voxel cells with jittered walls -> uneven chunks
        let mut cells: Keys<(V3, f32)> = Keys::default();
        let mut kill = vec![];
        for &a in &sol {
            let a = a as usize;
            if st[a] != 1 {
                continue;
            }
            let (x, y, z) = (
                l[0] + (a % n) as i32,
                l[1] + ((a / n) % n) as i32,
                l[2] + (a / n / n) as i32,
            );
            let p = v3(x as f32, y as f32, z as f32);
            let w = p + v3(
                vn3(p * 0.21),
                vn3(p * 0.21 + v3(9.0, 0.0, 0.0)),
                vn3(p * 0.21 + v3(0.0, 9.0, 0.0)),
            ) * 2.6;
            let key = (
                (w.x / 5.5).floor() as i32,
                (w.y / 5.0).floor() as i32,
                (w.z / 5.5).floor() as i32,
            );
            let e = cells.entry(key).or_insert((v3(0.0, 0.0, 0.0), 0.0));
            e.0 += p * VOX;
            e.1 += 1.0;
            kill.push((x, y, z));
        }
        if kill.is_empty() {
            return out;
        }
        let v = VOX.powi(3);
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
        let b = B as i32;
        let key = (x.div_euclid(b), y.div_euclid(b), z.div_euclid(b));
        if let Some(&i) = self.map.get(&key) {
            let a = (z.rem_euclid(b) as usize * B + y.rem_euclid(b) as usize) * B
                + x.rem_euclid(b) as usize;
            let br = &mut self.bricks[i];
            if force || br.phi[a] > 0.0 {
                br.phi[a] = FAR;
                br.dirty = true;
            }
        }
    }
    pub fn volume(&self) -> f32 {
        self.bricks
            .iter()
            .map(|b| {
                b.phi
                    .iter()
                    .map(|p| clamp(0.5 - p / VOX, 0.0, 1.0))
                    .sum::<f32>()
            })
            .sum::<f32>()
            * VOX.powi(3)
    }
}
