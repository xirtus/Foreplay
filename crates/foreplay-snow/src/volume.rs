//! Signed-distance snow: hand-sized balls on dense grids, forts and snowmen on sparse bricks.
//! Adding snow is a polynomial smooth union, digging a smooth subtraction, padding a local
//! smoothing of the field. Meshes come from surface nets.
use crate::util::*;
pub use foreplay_lattice::volume::{BN, Ball, Blob, FAR, KeyHash, Keys, Mesh, Shape, surface_nets};

pub const B: usize = 16;
pub const B3: usize = B * B * B;
pub const VOX: f32 = 0.03;
#[derive(Debug)]
pub struct Brick {
    pub key: (i32, i32, i32),
    pub phi: Vec<f32>,
    pub dirty: bool,
    pub solid: u32,
    /// metres its faces have melted back, on the scale of [`World::melted`]
    pub melted: f32,
}
type DetachCell = ((i32, i32, i32), (V3, f32));

#[derive(Debug, Default)]
struct DetachScratch {
    /// 1-bit per voxel (`1` = solid and not yet supported, `0` = air or supported).
    /// Always all-zero on entry and exit.
    unsup: Vec<u64>,
    /// Solid voxels packed as `(z << 14) | (y << 7) | x` (`n <= 128`).
    sol: Vec<u32>,
    /// Flood-fill stack packed as `(z << 14) | (y << 7) | x`.
    stack: Vec<u32>,
    /// Ground-height column cache (`f32::NAN` = uncomputed). Always all-NaN on entry and exit.
    gy: Vec<f32>,
    gy_dirty: Vec<u32>,
    cells: Keys<(V3, f32)>,
    ks: Vec<DetachCell>,
    kill: Vec<(i32, i32, i32)>,
}

const MELT_D: usize = B + 2;
const VN3_KX: u32 = 374761393;
const VN3_KY: u32 = 668265263;
const VN3_DZ: u32 = 7919u32
    .wrapping_mul(VN3_KX)
    .wrapping_sub(6271u32.wrapping_mul(VN3_KY));

#[inline(always)]
fn vn3_four(b: u32) -> [f32; 4] {
    let mut h = [
        b,
        b.wrapping_add(VN3_KX),
        b.wrapping_add(VN3_KY),
        b.wrapping_add(VN3_KX.wrapping_add(VN3_KY)),
    ];
    let mut o = [0.0f32; 4];
    for i in 0..4 {
        h[i] = (h[i] ^ (h[i] >> 13)).wrapping_mul(1274126177);
        o[i] = ((h[i] ^ (h[i] >> 16)) >> 8) as i32 as f32;
    }
    o
}

#[inline(always)]
fn vn3_slice_e(b: u32, w: f32) -> [f32; 4] {
    let c = vn3_four(b);
    let d = vn3_four(b.wrapping_add(VN3_DZ));
    [
        c[0] + (d[0] - c[0]) * w,
        c[1] + (d[1] - c[1]) * w,
        c[2] + (d[2] - c[2]) * w,
        c[3] + (d[3] - c[3]) * w,
    ]
}

#[inline(always)]
fn vn3_eval_e(e: [f32; 4], u: f32, v: f32) -> f32 {
    lerp(lerp(e[0], e[1], u), lerp(e[2], e[3], u), v) * (2.0 / 16777216.0) - 1.0
}

#[inline(always)]
fn vn3_base_yz(iy: u32, iz: u32) -> u32 {
    iz.wrapping_mul(7919)
        .wrapping_mul(VN3_KX)
        .wrapping_add(iy.wrapping_sub(iz.wrapping_mul(6271)).wrapping_mul(VN3_KY))
}

#[inline(always)]
fn smoothstep(t: f32) -> f32 {
    t * t * (3.0 - 2.0 * t)
}

#[inline(always)]
fn fill_melt_halo(bricks: &[Brick], map: &Keys<usize>, id: usize, a: &mut [f32; MELT_D * MELT_D * MELT_D]) -> [Option<usize>; 6] {
    const D: usize = MELT_D;
    let (bx, by, bz) = bricks[id].key;
    let neighbors = [
        map.get(&(bx - 1, by, bz)).copied(),
        map.get(&(bx + 1, by, bz)).copied(),
        map.get(&(bx, by - 1, bz)).copied(),
        map.get(&(bx, by + 1, bz)).copied(),
        map.get(&(bx, by, bz - 1)).copied(),
        map.get(&(bx, by, bz + 1)).copied(),
    ];
    let src = &bricks[id].phi;
    // Interior B×B×B
    for k in 0..B {
        let dst_z = (k + 1) * D * D;
        let src_z = k * B * B;
        for j in 0..B {
            let dst_row = dst_z + (j + 1) * D + 1;
            let src_row = src_z + j * B;
            a[dst_row..dst_row + B].copy_from_slice(&src[src_row..src_row + B]);
        }
    }
    // -Z face (z = 0, copy k = B - 1 of -Z neighbor)
    match neighbors[4] {
        Some(ni) => {
            let nphi = &bricks[ni].phi;
            let src_z = (B - 1) * B * B;
            for j in 0..B {
                let dst_row = (j + 1) * D + 1;
                let src_row = src_z + j * B;
                a[dst_row..dst_row + B].copy_from_slice(&nphi[src_row..src_row + B]);
            }
        }
        None => {
            for j in 0..B {
                let dst_row = (j + 1) * D + 1;
                a[dst_row..dst_row + B].fill(FAR);
            }
        }
    }
    // +Z face (z = B + 1, copy k = 0 of +Z neighbor)
    match neighbors[5] {
        Some(ni) => {
            let nphi = &bricks[ni].phi;
            let dst_z = (B + 1) * D * D;
            for j in 0..B {
                let dst_row = dst_z + (j + 1) * D + 1;
                let src_row = j * B;
                a[dst_row..dst_row + B].copy_from_slice(&nphi[src_row..src_row + B]);
            }
        }
        None => {
            let dst_z = (B + 1) * D * D;
            for j in 0..B {
                let dst_row = dst_z + (j + 1) * D + 1;
                a[dst_row..dst_row + B].fill(FAR);
            }
        }
    }
    // -Y face (y = 0, copy j = B - 1 of -Y neighbor)
    match neighbors[2] {
        Some(ni) => {
            let nphi = &bricks[ni].phi;
            for k in 0..B {
                let dst_row = (k + 1) * D * D + 1;
                let src_row = (k * B + (B - 1)) * B;
                a[dst_row..dst_row + B].copy_from_slice(&nphi[src_row..src_row + B]);
            }
        }
        None => {
            for k in 0..B {
                let dst_row = (k + 1) * D * D + 1;
                a[dst_row..dst_row + B].fill(FAR);
            }
        }
    }
    // +Y face (y = B + 1, copy j = 0 of +Y neighbor)
    match neighbors[3] {
        Some(ni) => {
            let nphi = &bricks[ni].phi;
            for k in 0..B {
                let dst_row = (k + 1) * D * D + (B + 1) * D + 1;
                let src_row = k * B * B;
                a[dst_row..dst_row + B].copy_from_slice(&nphi[src_row..src_row + B]);
            }
        }
        None => {
            for k in 0..B {
                let dst_row = (k + 1) * D * D + (B + 1) * D + 1;
                a[dst_row..dst_row + B].fill(FAR);
            }
        }
    }
    // -X face (x = 0, copy i = B - 1 of -X neighbor)
    match neighbors[0] {
        Some(ni) => {
            let nphi = &bricks[ni].phi;
            for k in 0..B {
                let dst_z = (k + 1) * D * D;
                let src_z = k * B * B;
                for j in 0..B {
                    a[dst_z + (j + 1) * D] = nphi[src_z + j * B + (B - 1)];
                }
            }
        }
        None => {
            for k in 0..B {
                let dst_z = (k + 1) * D * D;
                for j in 0..B {
                    a[dst_z + (j + 1) * D] = FAR;
                }
            }
        }
    }
    // +X face (x = B + 1, copy i = 0 of +X neighbor)
    match neighbors[1] {
        Some(ni) => {
            let nphi = &bricks[ni].phi;
            for k in 0..B {
                let dst_z = (k + 1) * D * D;
                let src_z = k * B * B;
                for j in 0..B {
                    a[dst_z + (j + 1) * D + (B + 1)] = nphi[src_z + j * B];
                }
            }
        }
        None => {
            for k in 0..B {
                let dst_z = (k + 1) * D * D;
                for j in 0..B {
                    a[dst_z + (j + 1) * D + (B + 1)] = FAR;
                }
            }
        }
    }
    neighbors
}

#[inline(always)]
fn melt_brick_stencil(
    a: &[f32; MELT_D * MELT_D * MELT_D],
    dst: &mut [f32],
    bx: i32,
    by: i32,
    bz: i32,
    due: f32,
) -> f32 {
    const D: usize = MELT_D;
    let b = B as i32;
    let mut dv = 0.0f32;
    for k in 0..B {
        let wz = (bz * b + k as i32) as f32 * VOX;
        let pz = wz * 6.0;
        let fz = pz.floor();
        let iz = fz as i32 as u32;
        let w_noise = smoothstep(pz - fz);
        let z_off = (k + 1) * D * D;
        for j in 0..B {
            let base = z_off + (j + 1) * D + 1;
            let row_o = &a[base..base + B];
            let row_xm = &a[base - 1..base - 1 + B];
            let row_xp = &a[base + 1..base + 1 + B];
            let row_ym = &a[base - D..base - D + B];
            let row_yp = &a[base + D..base + D + B];
            let row_zm = &a[base - D * D..base - D * D + B];
            let row_zp = &a[base + D * D..base + D * D + B];

            let mut g2_row = [0.0f32; B];
            let mut max_g2 = 0.0f32;
            for i in 0..B {
                let o = row_o[i];
                let gx = (row_xm[i].max(row_xp[i]) - o).max(0.0);
                let gy = (row_ym[i].max(row_yp[i]) - o).max(0.0);
                let gz = (row_zm[i].max(row_zp[i]) - o).max(0.0);
                let g2 = gx * gx + gy * gy + gz * gz;
                g2_row[i] = g2;
                max_g2 = max_g2.max(g2);
            }
            if max_g2 <= 0.0 {
                continue;
            }
            let phi_row = &mut dst[(k * B + j) * B..(k * B + j) * B + B];
            let wy = (by * b + j as i32) as f32 * VOX;
            let py = wy * 6.0;
            let fy = py.floor();
            let iy = fy as i32 as u32;
            let v_noise = smoothstep(py - fy);
            let b_yz = vn3_base_yz(iy, iz);
            let mut cached_ix: Option<u32> = None;
            let mut cached_e = [0.0f32; 4];
            for i in 0..B {
                let g2 = g2_row[i];
                if g2 <= 0.0 {
                    continue;
                }
                let o = row_o[i];
                let px = ((bx * b + i as i32) as f32 * VOX) * 6.0;
                let fx = px.floor();
                let ix = fx as i32 as u32;
                if cached_ix != Some(ix) {
                    cached_e = vn3_slice_e(ix.wrapping_mul(VN3_KX).wrapping_add(b_yz), w_noise);
                    cached_ix = Some(ix);
                }
                let u_noise = smoothstep(px - fx);
                let cup = 1.0 + 0.4 * vn3_eval_e(cached_e, u_noise, v_noise);
                let v = (o + due * cup * g2.sqrt() / VOX).min(FAR);
                dv += clamp(0.5 - o / VOX, 0.0, 1.0) - clamp(0.5 - v / VOX, 0.0, 1.0);
                phi_row[i] = v;
            }
        }
    }
    dv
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
    /// metres every face should have melted back by now; bricks catch up a few at a time
    pub melted: f32,
    cursor: usize,
    detach_scratch: DetachScratch,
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
            melted: 0.0,
            cursor: 0,
            detach_scratch: DetachScratch::default(),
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
                                melted: self.melted,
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
        if self.bricks.is_empty() {
            return vec![];
        }
        let g = |a: f32| (a / VOX).floor() as i32;
        let l = [g(c.x - r), g(c.y - r), g(c.z - r)];
        let n = ((2.0 * r / VOX).ceil() as usize + 1).min(128);
        let n2 = n * n;
        let words = (n2 * n).div_ceil(64);
        let mut ds = std::mem::take(&mut self.detach_scratch);
        if ds.unsup.len() < words {
            ds.unsup.resize(words, 0);
        }
        ds.sol.clear();
        for br in &self.bricks {
            let o = [
                br.key.0 * B as i32 - l[0],
                br.key.1 * B as i32 - l[1],
                br.key.2 * B as i32 - l[2],
            ];
            if o[0] >= n as i32
                || o[0] + B as i32 <= 0
                || o[1] >= n as i32
                || o[1] + B as i32 <= 0
                || o[2] >= n as i32
                || o[2] + B as i32 <= 0
            {
                continue;
            }
            let k0 = (-o[2]).max(0) as usize;
            let k1 = (n as i32 - o[2]).min(B as i32) as usize;
            let j0 = (-o[1]).max(0) as usize;
            let j1 = (n as i32 - o[1]).min(B as i32) as usize;
            let i0 = (-o[0]).max(0) as usize;
            let i1 = (n as i32 - o[0]).min(B as i32) as usize;
            let x0 = (o[0] + i0 as i32) as usize;
            for k in k0..k1 {
                let z = (o[2] + k as i32) as usize;
                let z_q = z * n2;
                let z_code = z << 14;
                let phi_z = k * B * B;
                for j in j0..j1 {
                    let y = (o[1] + j as i32) as usize;
                    let q_base = z_q + y * n + x0;
                    let code_base = z_code | (y << 7) | x0;
                    let phi_start = phi_z + j * B + i0;
                    let phi_end = phi_z + j * B + i1;
                    let row = &br.phi[phi_start..phi_end];
                    // Fast SIMD-friendly min scan skips all-air rows without branch mispredicts.
                    let mut row_min = 0.0f32;
                    for &p in row {
                        row_min = row_min.min(p);
                    }
                    if row_min >= 0.0 {
                        continue;
                    }
                    for (off, &p) in row.iter().enumerate() {
                        if p < 0.0 {
                            let q = q_base + off;
                            ds.unsup[q >> 6] |= 1u64 << (q & 63);
                            ds.sol.push((code_base + off) as u32);
                        }
                    }
                }
            }
        }
        if ds.sol.is_empty() {
            self.detach_scratch = ds;
            return vec![];
        }
        ds.stack.clear();
        if ds.gy.len() < n2 {
            ds.gy.resize(n2, f32::NAN);
        }
        ds.gy_dirty.clear();
        let n_m1 = n - 1;
        for &code in &ds.sol {
            let x = (code & 0x7f) as usize;
            let y = ((code >> 7) & 0x7f) as usize;
            let z = (code >> 14) as usize;
            let col = z * n + x;
            let qy = &mut ds.gy[col];
            if qy.is_nan() {
                *qy = ground(
                    (l[0] + x as i32) as f32 * VOX,
                    (l[2] + z as i32) as f32 * VOX,
                );
                ds.gy_dirty.push(col as u32);
            }
            let edge = x == 0 || z == 0 || y == 0 || x == n_m1 || z == n_m1 || y == n_m1;
            if edge || (l[1] + y as i32) as f32 * VOX < *qy + VOX * 1.5 {
                let a = (z * n + y) * n + x;
                ds.unsup[a >> 6] &= !(1u64 << (a & 63));
                ds.stack.push(code);
            }
        }
        for &col in &ds.gy_dirty {
            ds.gy[col as usize] = f32::NAN;
        }
        ds.gy_dirty.clear();

        while let Some(code) = ds.stack.pop() {
            let x = (code & 0x7f) as usize;
            let y = ((code >> 7) & 0x7f) as usize;
            let z = (code >> 14) as usize;
            let a = (z * n + y) * n + x;
            let mut go = |nq: usize, ncode: u32| {
                let word = &mut ds.unsup[nq >> 6];
                let bit = 1u64 << (nq & 63);
                if (*word & bit) != 0 {
                    *word &= !bit;
                    ds.stack.push(ncode);
                }
            };
            if x > 0 {
                go(a - 1, code - 1);
            }
            if x < n_m1 {
                go(a + 1, code + 1);
            }
            if y > 0 {
                go(a - n, code - 128);
            }
            if y < n_m1 {
                go(a + n, code + 128);
            }
            if z > 0 {
                go(a - n2, code - 16384);
            }
            if z < n_m1 {
                go(a + n2, code + 16384);
            }
        }
        // unsupported voxels: group in 3-voxel cells with jittered walls -> uneven chunks
        ds.cells.clear();
        ds.kill.clear();
        // Bit-exact cached 3-channel vn3: consecutive voxels along X share integer cells & w.
        let mut c0_key: Option<(u32, u32, u32, u32)> = None;
        let mut c0_e = [0.0f32; 4];
        let mut c1_key: Option<(u32, u32, u32, u32)> = None;
        let mut c1_e = [0.0f32; 4];
        let mut c2_key: Option<(u32, u32, u32, u32)> = None;
        let mut c2_e = [0.0f32; 4];
        for &code in &ds.sol {
            let x = (code & 0x7f) as usize;
            let y = ((code >> 7) & 0x7f) as usize;
            let z = (code >> 14) as usize;
            let a = (z * n + y) * n + x;
            let word = &mut ds.unsup[a >> 6];
            let bit = 1u64 << (a & 63);
            if (*word & bit) == 0 {
                continue;
            }
            *word &= !bit;
            let (wx, wy, wz) = (l[0] + x as i32, l[1] + y as i32, l[2] + z as i32);
            let p = v3(wx as f32, wy as f32, wz as f32);
            let q = p * 0.21;
            let (fx0, fy0, fz0) = (q.x.floor(), q.y.floor(), q.z.floor());
            let (ix0, iy0, iz0) = (fx0 as i32 as u32, fy0 as i32 as u32, fz0 as i32 as u32);
            let u0 = smoothstep(q.x - fx0);
            let v0 = smoothstep(q.y - fy0);
            let w0 = smoothstep(q.z - fz0);
            let wb = w0.to_bits();

            let k0 = (ix0, iy0, iz0, wb);
            if c0_key != Some(k0) {
                c0_e = vn3_slice_e(ix0.wrapping_mul(VN3_KX).wrapping_add(vn3_base_yz(iy0, iz0)), w0);
                c0_key = Some(k0);
            }
            let n0 = vn3_eval_e(c0_e, u0, v0);

            let qx1 = q.x + 9.0;
            let fx1 = qx1.floor();
            let ix1 = fx1 as i32 as u32;
            let u1 = smoothstep(qx1 - fx1);
            let k1 = (ix1, iy0, iz0, wb);
            if c1_key != Some(k1) {
                c1_e = vn3_slice_e(ix1.wrapping_mul(VN3_KX).wrapping_add(vn3_base_yz(iy0, iz0)), w0);
                c1_key = Some(k1);
            }
            let n1 = vn3_eval_e(c1_e, u1, v0);

            let qy2 = q.y + 9.0;
            let fy2 = qy2.floor();
            let iy2 = fy2 as i32 as u32;
            let v2 = smoothstep(qy2 - fy2);
            let k2 = (ix0, iy2, iz0, wb);
            if c2_key != Some(k2) {
                c2_e = vn3_slice_e(ix0.wrapping_mul(VN3_KX).wrapping_add(vn3_base_yz(iy2, iz0)), w0);
                c2_key = Some(k2);
            }
            let n2 = vn3_eval_e(c2_e, u0, v2);

            let w = p + v3(n0, n1, n2) * 2.6;
            let key = (
                (w.x / 5.5).floor() as i32,
                (w.y / 5.0).floor() as i32,
                (w.z / 5.5).floor() as i32,
            );
            let e = ds.cells.entry(key).or_insert((v3(0.0, 0.0, 0.0), 0.0));
            e.0 += p * VOX;
            e.1 += 1.0;
            ds.kill.push((wx, wy, wz));
        }
        let mut out = vec![];
        if ds.kill.is_empty() {
            self.detach_scratch = ds;
            return out;
        }
        let v = VOX.powi(3);
        ds.ks.clear();
        ds.ks.extend(ds.cells.drain());
        ds.ks.sort_by_key(|a| a.0);
        out.reserve(ds.ks.len());
        for &(_, (s, w)) in &ds.ks {
            out.push((s * (1.0 / w), (w * v * 0.2387).dcbrt(), w * v * self.rho));
        }
        let b = B as i32;
        let mut last: Option<((i32, i32, i32), usize)> = None;
        let mut brick_id = |map: &Keys<usize>, key: (i32, i32, i32)| -> Option<usize> {
            if let Some((lk, li)) = last
                && lk == key
            {
                return Some(li);
            }
            let id = map.get(&key).copied()?;
            last = Some((key, id));
            Some(id)
        };
        for &(x, y, z) in &ds.kill {
            let key = (x.div_euclid(b), y.div_euclid(b), z.div_euclid(b));
            let (rx, ry, rz) = (
                x.rem_euclid(b) as usize,
                y.rem_euclid(b) as usize,
                z.rem_euclid(b) as usize,
            );
            if let Some(i) = brick_id(&self.map, key) {
                let br = &mut self.bricks[i];
                let a = (rz * B + ry) * B + rx;
                br.phi[a] = FAR;
                br.dirty = true;
                if rx > 0 && rx < B - 1 && ry > 0 && ry < B - 1 && rz > 0 && rz < B - 1 {
                    for nb in [a + 1, a - 1, a + B, a - B, a + B * B, a - B * B] {
                        if br.phi[nb] > 0.0 {
                            br.phi[nb] = FAR;
                        }
                    }
                    continue;
                }
            }
            for (dx, dy, dz) in [
                (1, 0, 0),
                (-1, 0, 0),
                (0, 1, 0),
                (0, -1, 0),
                (0, 0, 1),
                (0, 0, -1),
            ] {
                let (nx, ny, nz) = (x + dx, y + dy, z + dz);
                let nkey = (nx.div_euclid(b), ny.div_euclid(b), nz.div_euclid(b));
                if let Some(i) = brick_id(&self.map, nkey) {
                    let a = (nz.rem_euclid(b) as usize * B + ny.rem_euclid(b) as usize) * B
                        + nx.rem_euclid(b) as usize;
                    let br = &mut self.bricks[i];
                    if br.phi[a] > 0.0 {
                        br.phi[a] = FAR;
                        br.dirty = true;
                    }
                }
            }
        }
        self.detach_scratch = ds;
        out
    }
    /// Melt up to `share` bricks back to [`World::melted`]. Returns the kilograms gone and where, one entry a brick.
    pub fn melt(&mut self, share: usize) -> Vec<(V3, f32)> {
        /// Bricks wait until this much is due: a hair's breadth is not worth a new mesh.
        const STEP: f32 = 0.0008;
        let mut out = vec![];
        let n = self.bricks.len();
        if n == 0 || share == 0 {
            return out;
        }
        let mut a = [FAR; MELT_D * MELT_D * MELT_D];
        let half = B as f32 * VOX * 0.5;
        let vox3 = VOX.powi(3);
        for _ in 0..n {
            if out.len() >= share {
                break;
            }
            self.cursor = (self.cursor + 1) % n;
            let id = self.cursor;
            let due = self.melted - self.bricks[id].melted;
            if due < STEP {
                continue;
            }
            let due = due.min(VOX * 0.5);
            self.bricks[id].melted += due;
            if self.bricks[id].phi.iter().all(|&p| p >= FAR) {
                continue;
            }
            let (bx, by, bz) = self.bricks[id].key;
            let neighbors = fill_melt_halo(&self.bricks, &self.map, id, &mut a);
            let dv = melt_brick_stencil(&a, &mut self.bricks[id].phi, bx, by, bz, due);
            self.bricks[id].dirty = true;
            for ni in neighbors.into_iter().flatten() {
                self.bricks[ni].dirty = true;
            }
            for dz in -1..=1 {
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        if (dx != 0) as u8 + (dy != 0) as u8 + (dz != 0) as u8 <= 1 {
                            continue;
                        }
                        if let Some(&q) = self.map.get(&(bx + dx, by + dy, bz + dz)) {
                            self.bricks[q].dirty = true;
                        }
                    }
                }
            }
            let mid = v3(bx as f32, by as f32, bz as f32) * (B as f32 * VOX);
            out.push((mid + v3(half, half, half), dv * vox3 * self.rho));
        }
        out
    }
    #[cfg(test)]
    pub(crate) fn set_cursor(&mut self, c: usize) {
        self.cursor = c;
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
