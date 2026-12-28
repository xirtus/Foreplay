//! Persistent sand surface at 12.5 mm. Each column stores bedrock height, sand depth, dry bulk
//! density, looseness (0 = set, 1 = freshly turned) and a moisture offset from what the water
//! table and the last wave would give. Every operator conserves mass = depth * density.
use crate::util::*;

pub const N: usize = 2048;
pub const CELL: f32 = 0.0125;
pub const HALF: f32 = N as f32 * CELL * 0.5;
pub const TILE: usize = 32;
pub const NT: usize = N / TILE;
pub const AREA: f32 = CELL * CELL;
/// Sand above the hard floor everywhere at the start.
pub const BASE: f32 = 1.6;
pub const RHO_LOOSE: f32 = 1460.0;
pub const RHO_SET: f32 = 1600.0;
pub const RHO_PACK: f32 = 1720.0;

// ---- material laws (sources in research.md) ----
/// Pore saturation at height `z` above the water table: van Genuchten drying curve fitted at
/// Noordwijk beach (alpha 3.5 /m, n 4.5, residual 0.03 of the pores). Lives in the shared
/// wetness model now, the same curve bit for bit.
pub use foreplay_wetness::retention;
/// Capillary cohesion in kPa against saturation: a plateau with a cliff at each end.
#[inline(always)]
pub fn cohesion(s: f32) -> f32 {
    const X: [f32; 9] = [0.0, 0.01, 0.10, 0.30, 0.40, 0.85, 0.95, 0.985, 1.0];
    const Y: [f32; 9] = [0.0, 0.10, 0.70, 1.00, 1.20, 1.20, 0.80, 0.12, 0.0];
    let s = clamp(s, 0.0, 1.0);
    let mut i = 0;
    while i < 7 && s > X[i + 1] {
        i += 1;
    }
    lerp(Y[i], Y[i + 1], (s - X[i]) / (X[i + 1] - X[i]))
}
/// Tallest step (m) that stands over a run of `run` metres. Set damp sand holds a face up to its
/// Culmann height, 4c / (rho g) tan(45 + phi/2), which is 0.45 m for each kPa of cohesion.
#[inline(always)]
pub fn step_limit(s: f32, loose: f32, run: f32) -> f32 {
    let c = cohesion(s);
    let q = clamp(c, 0.0, 1.0);
    let set = run * 0.70 + 0.43 * (c - 0.25).max(0.0);
    let turned = run * lerp(0.60, 1.25, q); // dry 31 degrees, damp clods about 50
    let mut t = lerp(set, turned, smooth(0.15, 0.60, loose));
    if s > 0.95 {
        t = lerp(t, run * lerp(0.52, 0.38, loose), smooth(0.95, 0.99, s)); // drowned sand runs
    }
    t
}
/// How deep a bare foot sinks (m) for a load in kPa. 80 kPa is a walking 70 kg adult.
pub fn sink_depth(s: f32, loose: f32, water: f32, kpa: f32) -> f32 {
    let dry = 0.045;
    let damp = lerp(0.008, 0.030, loose);
    let full = lerp(0.017, 0.045, loose);
    let q = clamp(cohesion(s) / 0.9, 0.0, 1.0);
    let mut d = lerp(dry, damp, q);
    d = lerp(d, full, smooth(0.93, 0.99, s));
    d = lerp(d, 0.045, smooth(0.01, 0.12, water));
    d * (kpa / 80.0).dpowf(0.6)
}

// ---- the untouched beach ----
/// Beach profile against z: sea at -z, dunes at +z. y = 0 is the still water level.
pub fn profile(z: f32) -> f32 {
    let s = z + 4.0; // distance landward of the still water line
    if s < 0.0 {
        // concave below water, with a low bar where the bores re-form
        let d = -s;
        -(0.075 * d - 0.0009 * d * d).min(1.62) + 0.10 * (-(d - 11.0) * (d - 11.0) / 9.0).dexp()
    } else {
        // lively face at 1 in 11, rolling over into a flat berm
        let face = 0.092 * s;
        smin(face, 0.90 + 0.012 * s, 0.35)
    }
}
pub fn base_at(x: f32, z: f32) -> f32 {
    let mut y = profile(z);
    // broad cusps along the shore
    y += 0.035 * (x * 0.62 + 0.8).dcos() * smooth(-8.0, 0.0, z) * smooth(8.0, 2.0, z);
    let dry = smooth(4.5, 7.5, z);
    if dry > 0.0 {
        // wind ripples that wander, fork and die out, over old trampled hollows
        let w = vn2(x * 0.7, z * 0.7) * 1.1
            + vn2(x * 1.9 + 5.0, z * 2.6) * 0.55
            + vn2(x * 5.3, z * 6.1 + 2.0) * 0.22;
        let (a, b) = (
            ((x * 0.25 + z) * 58.0 + w * 9.0).dsin(),
            ((x * 0.42 + z) * 71.0 + w * 7.0 + 2.0).dsin(),
        );
        let m = smooth(-0.25, 0.25, vn2(x * 1.3 + 40.0, z * 1.7));
        let r = lerp(a, b, m) * (0.55 + 0.45 * vn2(x * 3.1 + 8.0, z * 3.7));
        y += dry
            * (0.0036 * r * smooth(-0.30, 0.45, vn2(x * 0.45 + 9.0, z * 0.45))
                + 0.030 * vn2(x * 0.9 + 3.0, z * 0.9)
                + 0.014 * vn2(x * 2.6, z * 2.6 + 7.0)
                + 0.006 * vn2(x * 6.7 + 1.0, z * 6.7));
        y += dry * 0.16 * smooth(9.0, 15.0, z) * (0.6 + 0.5 * vn2(x * 0.22, z * 0.22));
    }
    y
}

#[derive(Debug, Clone, Copy, Default)]
pub struct StampOut {
    pub sink: f32,
    pub wet: f32,
    pub mass: f32,
    pub loose: f32,
}
/// What the water model tells the sand, on its own coarser grid.
#[derive(Debug, Clone)]
pub struct Damp {
    pub nx: usize,
    pub nz: usize,
    pub z0: f32,
    pub table: Vec<f32>, // water table elevation
    pub skin: Vec<f32>,  // surface wetness left by the last wave
    pub zeta: Vec<f32>,  // water surface where covered, else -9
}
pub const R: usize = 8;
pub const DX: f32 = CELL * R as f32;
impl Damp {
    #[inline(always)]
    pub fn idx(&self, i: usize, j: usize) -> usize {
        // fine cell -> coarse cell
        let zc = (j as f32 * CELL - HALF - self.z0) / DX;
        let k = (zc as isize).clamp(0, self.nz as isize - 1) as usize;
        k * self.nx + (i / R).min(self.nx - 1)
    }
}
/// Bare foot outline in foot space: `a` along (toes +), `b` across (big toe +). Returns the
/// signed distance (m) and the relative load there.
pub fn foot_sd(a: f32, b: f32, len: f32) -> (f32, f32) {
    let k = len / 0.26;
    let (a, b) = (a / k, b / k);
    let c = |x: f32, y: f32, r: f32| ((a - x) * (a - x) + (b - y) * (b - y)).sqrt() - r;
    let heel = c(-0.098, 0.0, 0.031);
    let ball = smin(c(0.040, 0.018, 0.036), c(0.030, -0.018, 0.032), 0.03);
    // the outer edge joins heel and ball; the arch barely touches
    let t = clamp((a + 0.098) / 0.128, 0.0, 1.0);
    let ex = a - lerp(-0.098, 0.030, t);
    let ez = b + lerp(0.004, 0.022, t);
    let edge = (ex * ex + ez * ez).sqrt() - 0.021;
    let sole = smin(smin(heel, edge, 0.02), ball, 0.025);
    let mut toes = c(0.098, 0.030, 0.0155);
    for (x, y, r) in [
        (0.099, 0.006, 0.0105),
        (0.092, -0.012, 0.0098),
        (0.082, -0.027, 0.0090),
        (0.069, -0.040, 0.0085),
    ] {
        toes = toes.min(c(x, y, r));
    }
    let d = sole.min(toes);
    let load = if toes < sole {
        0.85
    } else {
        (1.0 - 0.22 * smooth(-0.075, -0.045, a) * smooth(0.0, -0.03, a - 0.012))
            * if a < -0.06 { 1.12 } else { 1.0 }
    };
    (d * k, load)
}

#[derive(Debug)]
pub struct Field {
    pub ground: Vec<f32>,
    pub h: Vec<f32>,
    pub rho: Vec<f32>,
    pub loose: Vec<f32>,
    pub ds: Vec<f32>,
    pub dirty: Vec<u8>,
    pub active: Vec<u8>, // slopes may move
    pub worked: Vec<u8>, // differs from the untouched beach: waves have something to smooth
    pub moist: Vec<u8>,  // moisture offsets still fading
    pub rebed: Vec<u8>,  // the water model must re-read these heights
    pub damp: Damp,
    /// Keep to what the browser version does, flaws and all: for comparing the two.
    pub as_in_browser: bool,
    pub staging: Vec<f32>,
    pub lost: f64,
    pub carried: Vec<f32>, // sand picked up by the last wash(), per coarse cell, kg/m2
    seq: u32,
    cursor: usize,
    rough: Vec<f32>,
    pub lut: Vec<f32>,
}

impl Field {
    pub fn new(nx: usize, nz: usize, z0: f32) -> Field {
        let n = N * N;
        let c = nx * nz;
        Field {
            ground: vec![0.0; n],
            h: vec![0.0; n],
            rho: vec![RHO_SET; n],
            loose: vec![0.0; n],
            ds: vec![0.0; n],
            dirty: vec![3; NT * NT], // 1 waits to be drawn, 2 differs from the untouched beach
            active: vec![0; NT * NT],
            worked: vec![0; NT * NT],
            moist: vec![0; NT * NT],
            rebed: vec![1; NT * NT],
            as_in_browser: false,
            damp: Damp {
                nx,
                nz,
                z0,
                table: vec![0.0; c],
                skin: vec![0.0; c],
                zeta: vec![-9.0; c],
            },
            staging: vec![0.0; TILE * TILE * 4],
            lost: 0.0,
            carried: vec![0.0; c],
            seq: 0,
            cursor: 0,
            rough: (0..128 * 128)
                .map(|q| {
                    1.0 + 0.12
                        * (vn2((q % 128) as f32 * 0.125, (q / 128) as f32 * 0.125) * 0.7
                            + vn2(40.0 + (q % 128) as f32 * 0.31, (q / 128) as f32 * 0.31) * 0.3)
                })
                .collect(),
            lut: (0..=256).map(|q| retention(q as f32 / 160.0)).collect(),
        }
    }
    pub fn reset(&mut self) {
        self.lost = 0.0;
        self.seq = 0;
        for t in 0..NT * NT {
            if self.dirty[t] & 2 == 0 {
                continue;
            }
            let (ti, tj) = ((t % NT) * TILE, (t / NT) * TILE);
            for j in tj..tj + TILE {
                let z = j as f32 * CELL - HALF;
                let l = 0.85 * smooth(5.0, 8.0, z); // the dry back beach is loose
                let r = j * N + ti..j * N + ti + TILE;
                for i in ti..ti + TILE {
                    self.ground[j * N + i] = base_at(i as f32 * CELL - HALF, z) - BASE;
                }
                self.h[r.clone()].fill(BASE);
                self.rho[r.clone()].fill(RHO_SET);
                self.ds[r.clone()].fill(0.0);
                self.loose[r].fill(l);
            }
            self.dirty[t] = 1;
        }
        self.rebed.fill(1);
        self.active.fill(0);
        self.worked.fill(0);
        self.moist.fill(0);
    }
    /// Saturation at height z above the table, from a table lookup.
    #[inline(always)]
    pub fn ret(&self, z: f32) -> f32 {
        if z <= 0.0 {
            return 1.0;
        }
        let q = z * 160.0;
        if q >= 255.0 {
            return self.lut[255];
        }
        let i = q as usize;
        lerp(self.lut[i], self.lut[i + 1], q - i as f32)
    }
    /// The same at an old surface: sun and wind dry the top where little water rises to it.
    #[inline(always)]
    fn air(&self, z: f32) -> f32 {
        self.ret(z) * (1.0 - 0.92 * smooth(0.25, 0.46, z))
    }
    /// Pore saturation of the surface at a cell.
    #[inline(always)]
    pub fn sat(&self, k: usize) -> f32 {
        let c = self.damp.idx(k % N, k / N);
        clamp(
            self.air(self.ground[k] + self.h[k] - self.damp.table[c])
                .max(self.damp.skin[c])
                + self.ds[k],
            0.0,
            1.0,
        )
    }
    #[inline(always)]
    fn ambient(&self, k: usize, y: f32) -> f32 {
        let c = self.damp.idx(k % N, k / N);
        self.own(k, c, y).max(self.damp.skin[c])
    }
    /// What the water table alone holds at height y of cell k. High on the beach the top
    /// hand's breadth has dried in the sun; dig through it and the sand is damp again.
    #[inline(always)]
    fn own(&self, k: usize, c: usize, y: f32) -> f32 {
        let tb = self.damp.table[c];
        let top = self.ground[k] + BASE;
        self.ret(y - tb)
            * (1.0
                - 0.92 * smooth(0.25, 0.46, (top - tb).max(y - tb)) * smooth(0.11, 0.05, top - y))
    }
    #[inline(always)]
    pub fn touch(&mut self, i: usize, j: usize) {
        let t = (j / TILE) * NT + i / TILE;
        self.dirty[t] = 3;
        self.active[t] = 1;
        self.worked[t] = 1;
        self.moist[t] = 1;
        self.rebed[t] = 1;
    }
    pub fn pack_tile(&mut self, t: usize) {
        let (ti, tj) = (t % NT, t / NT);
        let mut o = 0;
        for j in tj * TILE..(tj + 1) * TILE {
            for i in ti * TILE..(ti + 1) * TILE {
                let k = j * N + i;
                self.staging[o] = self.ground[k] + self.h[k];
                self.staging[o + 1] = (self.rho[k] - RHO_LOOSE) * (1.0 / (RHO_PACK - RHO_LOOSE));
                self.staging[o + 2] = self.ds[k];
                self.staging[o + 3] = self.loose[k];
                o += 4;
            }
        }
        self.dirty[t] &= 2;
    }
    #[inline(always)]
    fn at(x: f32, z: f32) -> (usize, f32, f32) {
        let fx = clamp((x + HALF) / CELL, 0.0, (N - 2) as f32);
        let fz = clamp((z + HALF) / CELL, 0.0, (N - 2) as f32);
        let (i, j) = (fx as usize, fz as usize);
        (j * N + i, fx - i as f32, fz - j as f32)
    }
    fn bil(&self, a: &[f32], x: f32, z: f32) -> f32 {
        let (k, u, v) = Field::at(x, z);
        lerp(lerp(a[k], a[k + 1], u), lerp(a[k + N], a[k + N + 1], u), v)
    }
    pub fn inside(x: f32, z: f32) -> bool {
        x.abs() < HALF - 0.1 && z.abs() < HALF - 0.1
    }
    pub fn surf(&self, x: f32, z: f32) -> f32 {
        if !(x.abs() < HALF && z.abs() < HALF) {
            return base_at(clamp(x, -HALF, HALF), z);
        }
        self.bil(&self.ground, x, z) + self.bil(&self.h, x, z)
    }
    pub fn density(&self, x: f32, z: f32) -> f32 {
        self.bil(&self.rho, x, z)
    }
    pub fn looseness(&self, x: f32, z: f32) -> f32 {
        self.bil(&self.loose, x, z)
    }
    /// Sand above the bedrock at (x, z).
    pub fn depth(&self, x: f32, z: f32) -> f32 {
        if !(x.abs() < HALF && z.abs() < HALF) {
            return 0.0;
        }
        self.bil(&self.h, x, z)
    }
    pub fn wetness(&self, x: f32, z: f32) -> f32 {
        self.sat(Field::at(x, z).0)
    }
    /// Saturation the sand would have at elevation y under (x, z), as if just dug open.
    pub fn wet_at(&self, x: f32, y: f32, z: f32) -> f32 {
        self.ambient(Field::at(x, z).0, y)
    }
    pub fn water_depth(&self, x: f32, z: f32) -> f32 {
        let (k, _, _) = Field::at(x, z);
        let c = self.damp.idx(k % N, k / N);
        (self.damp.zeta[c] - self.surf(x, z)).max(0.0)
    }
    pub fn normal(&self, x: f32, z: f32, e: f32) -> V3 {
        v3(
            self.surf(x - e, z) - self.surf(x + e, z),
            2.0 * e,
            self.surf(x, z - e) - self.surf(x, z + e),
        )
        .norm()
    }
    pub fn mass(&self) -> f64 {
        let mut s = 0.0f64;
        for (h, r) in self.h.chunks(N).zip(self.rho.chunks(N)) {
            let mut q = 0.0f32;
            let mut a = 0.0f64;
            for (n, (x, y)) in h.iter().zip(r).enumerate() {
                q += *x * *y - BASE * RHO_SET;
                if n & 63 == 63 {
                    a += q as f64;
                    q = 0.0;
                }
            }
            s += a + q as f64;
        }
        (s + (N * N) as f64 * (BASE * RHO_SET) as f64) * AREA as f64
    }
    #[inline(always)]
    fn range_span(lo: f32, hi: f32, r: f32) -> (usize, usize) {
        if !lo.is_finite() || !hi.is_finite() || !r.is_finite() || r < 0.0 || lo > hi {
            return (1, 0);
        }
        let min_i = 1.0_f64;
        let max_i = (N - 2) as f64;
        let lo_idx = ((lo as f64 - r as f64 + HALF as f64) / CELL as f64).floor();
        let hi_idx = ((hi as f64 + r as f64 + HALF as f64) / CELL as f64).ceil();
        if hi_idx < min_i || lo_idx > max_i {
            return (1, 0);
        }
        let a = lo_idx.clamp(min_i, max_i) as usize;
        let b = hi_idx.clamp(min_i, max_i) as usize;
        if a > b {
            (1, 0)
        } else {
            (a, b)
        }
    }
    #[inline(always)]
    pub fn range(x: f32, r: f32) -> (usize, usize) {
        Field::range_span(x, x, r)
    }
    /// Add sand of density `rho`, looseness and saturation `s` on top of a cell.
    #[inline(always)]
    pub fn add_cell(&mut self, k: usize, dh: f32, rho: f32, loose: f32, s: f32) {
        let h = self.h[k];
        let nh = h + dh;
        self.rho[k] = (h * self.rho[k] + dh * rho) / nh;
        let w = clamp(dh / 0.004, 0.0, 1.0);
        self.loose[k] = lerp(self.loose[k], loose, w);
        self.h[k] = nh;
        let c = self.damp.idx(k % N, k / N);
        let a = self
            .air(self.ground[k] + nh - self.damp.table[c])
            .max(self.damp.skin[c]);
        self.ds[k] = lerp(self.ds[k], s - a, w);
    }
    #[inline(always)]
    fn cut_cell(&mut self, k: usize, dh: f32, loose: f32) {
        self.h[k] -= dh;
        self.loose[k] = self.loose[k].min(0.4).max(loose);
        // freshly opened sand shows the moisture of its own depth
        let y = self.ground[k] + self.h[k];
        let c = self.damp.idx(k % N, k / N);
        let own = self.own(k, c, y);
        self.ds[k] = lerp(
            self.ds[k],
            own - self.air(y - self.damp.table[c]).max(self.damp.skin[c]),
            clamp(dh / 0.02, 0.0, 1.0),
        );
    }

    /// Spread `mass` kg as an oriented, lumpy Gaussian. Returns false if it fell off the map.
    #[allow(clippy::too_many_arguments)]
    pub fn deposit(
        &mut self,
        x: f32,
        z: f32,
        mass: f32,
        sx: f32,
        sz: f32,
        yaw: f32,
        s: f32,
        loose: f32,
        lump: f32,
    ) -> bool {
        if mass <= 0.0 {
            return true;
        }
        if !Field::inside(x, z) {
            self.lost += mass as f64;
            return false;
        }
        let rho = lerp(RHO_LOOSE, RHO_SET, 1.0 - loose);
        let (sx, sz) = (sx.max(CELL * 0.6), sz.max(CELL * 0.6));
        let r = sx.max(sz) * 2.4;
        let (i0, i1) = Field::range(x, r);
        let (j0, j1) = Field::range(z, r);
        let (c, sn) = (yaw.dcos(), yaw.dsin());
        self.seq = self.seq.wrapping_add(1);
        let sq = (self.seq % 4096) as i32;
        let w = |i: usize, j: usize| {
            let (dx, dz) = (i as f32 * CELL - HALF - x, j as f32 * CELL - HALF - z);
            let (a, b) = ((dx * c + dz * sn) / sx, (-dx * sn + dz * c) / sz);
            let q = a * a + b * b;
            if q > 5.6 {
                0.0
            } else {
                (-0.5 * q).dexp()
                    * (1.0
                        + lump
                            * (h3(i as i32 / 2, j as i32 / 2, sq) * 1.2 - 0.6
                                + vn2(i as f32 * 0.23 + sq as f32 * 3.7, j as f32 * 0.23)))
                    .max(0.03)
            }
        };
        let mut tot = 0.0;
        for j in j0..=j1 {
            for i in i0..=i1 {
                tot += w(i, j);
            }
        }
        if tot <= 0.0 {
            self.lost += mass as f64;
            return false;
        }
        let k0 = mass / (rho * AREA * tot);
        for j in j0..=j1 {
            for i in i0..=i1 {
                let dh = w(i, j) * k0;
                if dh > 0.0 {
                    self.add_cell(j * N + i, dh, rho, loose, s);
                    self.touch(i, j);
                }
            }
        }
        true
    }
    pub fn drop_grain(&mut self, x: f32, z: f32, kg: f32, s: f32) {
        if !Field::inside(x, z) {
            self.lost += kg as f64;
            return;
        }
        let (i, j) = (((x + HALF) / CELL) as usize, ((z + HALF) / CELL) as usize);
        self.add_cell(j * N + i, kg / (RHO_LOOSE * AREA), RHO_LOOSE, 1.0, s);
        self.touch(i, j);
    }

    /// How much water stands over a cell, 0 to 1.
    fn flooded(&self, i: usize, j: usize) -> f32 {
        let (d, y) = (
            &self.damp,
            self.ground[j * N + i] + self.h[j * N + i] + 0.004,
        );
        let over = |q: usize| (d.zeta[q] > y) as u32 as f32;
        if self.as_in_browser {
            return over(d.idx(i, j));
        }
        // blend over the water cells round it, or the cell's square outline shows in the sand
        let at = |x: f32, n: usize| {
            let x = (x - 0.5).clamp(0.0, n as f32 - 1.001);
            (x as usize, x.fract())
        };
        let (a, u) = at((i as f32 + 0.5) / R as f32, d.nx);
        let (b, v) = at((j as f32 * CELL - HALF - d.z0) / DX, d.nz);
        let q = b * d.nx + a;
        lerp(
            lerp(over(q), over(q + 1), u),
            lerp(over(q + d.nx), over(q + d.nx + 1), u),
            v,
        )
    }
    /// Weight on the foot, before it leaves: packed wet sand must spread its grains to shear, the
    /// pores open and drink the surface film. A pale matt ring appears around the foot.
    pub fn load_foot(&mut self, x: f32, z: f32, yaw: f32, len: f32, amount: f32) {
        let (s, c) = (yaw.dsin(), yaw.dcos());
        let r = len * 0.5 + 0.17;
        let (i0, i1) = Field::range(x, r);
        let (j0, j1) = Field::range(z, r);
        for j in j0..=j1 {
            for i in i0..=i1 {
                let k = j * N + i;
                let (dx, dz) = (i as f32 * CELL - HALF - x, j as f32 * CELL - HALF - z);
                // the ring is wider ahead of the ball, where the push goes
                let (d, _) = foot_sd(dx * s + dz * c, dx * c - dz * s, len);
                if d > 0.15 {
                    continue;
                }
                let n = 0.024 * vn2(i as f32 * 0.21, j as f32 * 0.21)
                    + 0.010 * vn2(i as f32 * 0.6, j as f32 * 0.6);
                // only pores that are nearly full can open and pull their water in
                let full = smooth(0.62, 0.92, self.sat(k) - self.ds[k].min(0.0));
                let w = smooth(0.125, 0.045, d + n) * (1.0 - self.loose[k]) * amount * full;
                if w > 0.02 {
                    // where water stands on the sand there is always more to drink
                    let cap = 0.62 * (1.0 - self.flooded(i, j));
                    let v = -cap * w;
                    if v < self.ds[k] {
                        self.ds[k] = v;
                        let t = (j / TILE) * NT + i / TILE;
                        self.moist[t] = 1;
                        self.dirty[t] = 3;
                    }
                }
            }
        }
    }
    /// One bare footprint. `side` is +1 for a left foot (big toe towards -x of the walker).
    #[allow(clippy::too_many_arguments)]
    pub fn stamp_foot(
        &mut self,
        x: f32,
        z: f32,
        yaw: f32,
        len: f32,
        side: f32,
        kpa: f32,
        seed: u32,
    ) -> StampOut {
        let (k0, _, _) = Field::at(x, z);
        let sat = self.sat(k0).max((self.sat(k0) - self.ds[k0]).min(1.0));
        let loose = self.looseness(x, z);
        let water = self.water_depth(x, z);
        let sink = sink_depth(sat, loose, water, kpa);
        let out0 = StampOut {
            sink,
            wet: sat,
            loose,
            mass: 0.0,
        };
        let (s, c) = (yaw.dsin(), yaw.dcos());
        let reach = len * 0.5 + 0.11;
        let (i0, i1) = Field::range(x, reach);
        let (j0, j1) = Field::range(z, reach);
        let sd = |i: usize, j: usize| {
            let (dx, dz) = (i as f32 * CELL - HALF - x, j as f32 * CELL - HALF - z);
            let (a, b) = (dx * s + dz * c, (dx * c - dz * s) * side);
            let (d, l) = foot_sd(a, b, len);
            (d, l, a)
        };
        // the sole lands on the mean plane under it
        let (mut y0, mut w0) = (0.0, 0.0);
        for j in j0..=j1 {
            for i in i0..=i1 {
                let (d, _, _) = sd(i, j);
                if d < 0.0 {
                    y0 += self.ground[j * N + i] + self.h[j * N + i];
                    w0 += 1.0;
                }
            }
        }
        if w0 < 3.0 {
            return out0;
        }
        let n = self.normal(x, z, 0.12);
        y0 /= w0;
        let dry = 1.0 - clamp(cohesion(sat) / 0.4, 0.0, 1.0);
        let mut moved = 0.0f32;
        for j in j0..=j1 {
            for i in i0..=i1 {
                let (d, load, a) = sd(i, j);
                let cov = clamp(0.5 - d / (CELL * 1.0), 0.0, 1.0);
                if cov <= 0.0 {
                    continue;
                }
                let k = j * N + i;
                let (dx, dz) = (i as f32 * CELL - HALF - x, j as f32 * CELL - HALF - z);
                let plane = y0 - (n.x * dx + n.z * dz) / n.y.max(0.3);
                // the push-off digs the toes in
                let toe = 1.0 + 0.35 * smooth(0.0, len * 0.4, a);
                let want = plane - sink * lerp(load, 1.0, 0.7 * dry) * toe;
                let cur = self.ground[k] + self.h[k];
                let new = lerp(cur, cur.min(want), cov);
                if new < cur - 1e-5 {
                    let h0 = self.h[k];
                    let m = h0 * self.rho[k];
                    let h1 = (new - self.ground[k]).max(0.01);
                    // compaction reaches a few centimetres; what the pores cannot take is pushed out
                    let room = (RHO_PACK - self.rho[k]).max(0.0) * 0.05 * (1.0 - 0.6 * dry);
                    let mv = (m - h1 * self.rho[k] - room).max(0.0);
                    moved += mv;
                    self.rho[k] = (m - mv) / h1;
                    self.h[k] = h1;
                    self.loose[k] = lerp(self.loose[k] * 0.35, 0.95, dry);
                    self.ds[k] = if sat > 0.80 { 0.35 } else { self.ds[k] * 0.3 };
                    self.touch(i, j);
                }
            }
        }
        // what left the hole stands around it: a thin cracked lip on damp sand, a soft roll on dry
        let rimw = lerp(0.016, 0.045, dry) + 0.4 * sink;
        let sdn = seed as i32;
        let wgt = |i: usize, j: usize| {
            let (d, _, a) = sd(i, j);
            if d < CELL * 0.3 || d > rimw * 2.4 {
                return 0.0;
            }
            let q = (d - rimw * 0.55) / (rimw * 0.6);
            let nn = 0.75
                + 0.5 * h3(i as i32 / 2, j as i32 / 2, sdn)
                + 0.7 * vn2(i as f32 * 0.31 + (seed % 997) as f32, j as f32 * 0.31);
            (-q * q).dexp() * nn.max(0.05) * (1.0 - 0.6 * a / len)
        };
        let mut tot = 0.0;
        for j in j0..=j1 {
            for i in i0..=i1 {
                tot += wgt(i, j);
            }
        }
        if tot > 0.0 && moved > 0.0 {
            for j in j0..=j1 {
                for i in i0..=i1 {
                    let w = wgt(i, j);
                    if w > 0.0 {
                        let k = j * N + i;
                        let keep = self.ds[k];
                        self.add_cell(
                            k,
                            moved * w / (tot * RHO_LOOSE),
                            RHO_LOOSE,
                            0.3 + 0.6 * dry,
                            sat.min(0.9),
                        );
                        self.ds[k] = keep.min(self.ds[k]);
                        self.touch(i, j);
                    }
                }
            }
        }
        StampOut {
            mass: moved * AREA,
            ..out0
        }
    }

    /// Cut everything above an ellipsoidal bowl (a hand, a shovel tip, a blast). Returns kg removed.
    #[allow(clippy::too_many_arguments)]
    pub fn carve(
        &mut self,
        x: f32,
        y: f32,
        z: f32,
        rx: f32,
        ry: f32,
        rz: f32,
        yaw: f32,
        rough: f32,
    ) -> f32 {
        let r = rx.max(rz) + CELL;
        let (i0, i1) = Field::range(x, r);
        let (j0, j1) = Field::range(z, r);
        let (c, s) = (yaw.dcos(), yaw.dsin());
        let mut m = 0.0;
        for j in j0..=j1 {
            for i in i0..=i1 {
                let (dx, dz) = (i as f32 * CELL - HALF - x, j as f32 * CELL - HALF - z);
                let (a, b) = ((dx * c - dz * s) / rx, (dx * s + dz * c) / rz);
                let n = 1.0
                    + rough
                        * (0.35 * vn2(i as f32 * 0.35, j as f32 * 0.35 + y * 9.0)
                            + 0.3 * (h2(i as i32, j as i32) - 0.5));
                let q = (a * a + b * b) * n;
                if q >= 1.0 {
                    continue;
                }
                let k = j * N + i;
                let bot = (y - ry * (1.0 - q).sqrt()).max(self.ground[k] + 0.02);
                let cur = self.ground[k] + self.h[k];
                if cur > bot {
                    let dh = cur - bot;
                    m += dh * self.rho[k];
                    self.cut_cell(k, dh, 0.22);
                    self.touch(i, j);
                }
            }
        }
        m * AREA
    }
    /// Cut a rectangle down to `ybot`, with edges that wander. Returns kg removed.
    #[allow(clippy::too_many_arguments)]
    pub fn carve_quad(
        &mut self,
        x: f32,
        z: f32,
        yaw: f32,
        hw: f32,
        hl: f32,
        ybot: f32,
        wander: f32,
    ) -> f32 {
        let r = hw + hl + 0.08;
        let (i0, i1) = Field::range(x, r);
        let (j0, j1) = Field::range(z, r);
        let (c, s) = (yaw.dcos(), yaw.dsin());
        let mut m = 0.0;
        for j in j0..=j1 {
            for i in i0..=i1 {
                let (wx, wz) = (i as f32 * CELL - HALF, j as f32 * CELL - HALF);
                let (dx, dz) = (wx - x, wz - z);
                let a = dx * s + dz * c;
                let b = dx * c - dz * s
                    + wander * (vn2(wx * 5.0, wz * 5.0) + 0.5 * vn2(wx * 14.0, wz * 14.0));
                let d = (a.abs() - hl).max(b.abs() - hw);
                let cov = clamp(0.5 - d / CELL, 0.0, 1.0);
                if cov <= 0.0 {
                    continue;
                }
                let k = j * N + i;
                let bot = ybot.max(self.ground[k] + 0.02);
                let cur = self.ground[k] + self.h[k];
                if cur > bot {
                    let dh = (cur - bot) * cov;
                    m += dh * self.rho[k];
                    self.cut_cell(k, dh, 0.12);
                    self.touch(i, j);
                }
            }
        }
        m * AREA
    }
    /// Press a disc: pat a mound, land a clod. Compacts, sets loose grains, flattens a little.
    pub fn press(&mut self, x: f32, z: f32, r: f32, amount: f32, flat: f32) -> f32 {
        self.apply_contact(&foreplay_ground::GroundContact {
            flat,
            ..foreplay_ground::GroundContact::paw([x, z], 0.0, r, amount * 80.0)
        })
    }

    /// Applies a shared [`foreplay_ground::GroundContact`] event (foot, paw or tyre) to this sand
    /// surface. Compacts, sets loose grains, flattens toward the mean plane while conserving mass,
    /// and returns the deepest sink (m).
    pub fn apply_contact(&mut self, contact: &foreplay_ground::GroundContact) -> f32 {
        let [x, z] = contact.at;
        let [ax, az] = contact.half;
        if !(ax > 0.0 && az > 0.0 && contact.kpa > 0.0) {
            return 0.0;
        }
        let amount = (contact.kpa / 80.0).max(0.0);
        let flat = contact.flat.max(0.0);
        let reach = contact.reach();
        let (i0, i1) = Field::range(x, reach);
        let (j0, j1) = Field::range(z, reach);
        let (s, c) = if contact.heading == 0.0 {
            (0.0, 1.0)
        } else {
            (contact.heading.dsin(), contact.heading.dcos())
        };
        let mut sink: f32 = 0.0;
        // flatten towards the mean plane, conserving the volume moved
        let (mut ys, mut ws) = (0.0, 0.0);
        let q = |i: usize, j: usize| {
            let (dx, dz) = (i as f32 * CELL - HALF - x, j as f32 * CELL - HALF - z);
            if contact.kind == foreplay_ground::ContactKind::Paw
                && contact.heading == 0.0
                && ax == az
            {
                return (dx * dx + dz * dz) / (ax * ax);
            }
            let (u, v) = ((dx * c + dz * s) / ax, (-dx * s + dz * c) / az);
            match contact.kind {
                foreplay_ground::ContactKind::Paw => u * u + v * v,
                foreplay_ground::ContactKind::Foot => {
                    let width = 0.70 + 0.30 * smooth(-0.35, 0.30, u)
                        - 0.12 * (-((u + 0.05) / 0.22).powi(2)).dexp();
                    u * u + (v / width).powi(2)
                }
                foreplay_ground::ContactKind::Tyre => u.abs().max(v.abs()),
            }
        };
        for j in j0..=j1 {
            for i in i0..=i1 {
                let p = q(i, j);
                if p < 1.0 {
                    let w = (1.0 - p) * (1.0 - p);
                    ys += w * (self.ground[j * N + i] + self.h[j * N + i]);
                    ws += w;
                }
            }
        }
        if ws <= 0.0 {
            return 0.0;
        }
        let ym = ys / ws;
        for j in j0..=j1 {
            for i in i0..=i1 {
                let p = q(i, j);
                if p >= 1.0 {
                    continue;
                }
                let k = j * N + i;
                let w = (1.0 - p) * (1.0 - p);
                let r0 = self.rho[k];
                if flat > 0.0 {
                    let dh = (ym - self.ground[k] - self.h[k]) * w * flat;
                    let dh = dh.max(0.02 - self.h[k]);
                    // moved at the cell's own density; the drift this makes is returned to the cell
                    self.h[k] += dh;
                    self.carry_fix(k, dh * r0);
                }
                let top = 0.06f32; // only the skin compacts
                let rs = lerp(self.rho[k], RHO_PACK.max(self.rho[k]), amount * (1.0 - p));
                let h0 = self.h[k];
                let dh = top.min(h0) * (1.0 - self.rho[k] / rs);
                self.h[k] = h0 - dh;
                self.rho[k] = h0 * self.rho[k] / (h0 - dh);
                self.loose[k] *= 1.0 - 0.8 * amount * (1.0 - p);
                sink = sink.max(dh);
                self.touch(i, j);
            }
        }
        sink
    }
    /// Book mass created by a flattening move so that the ledger stays exact.
    #[inline(always)]
    fn carry_fix(&mut self, _k: usize, kg_m2: f32) {
        self.lost -= (kg_m2 * AREA) as f64;
    }
    /// Drag a round body from a to b with its underside at `ybot`: a furrow with two banks.
    #[allow(clippy::too_many_arguments)]
    pub fn plough(
        &mut self,
        ax: f32,
        az: f32,
        bx: f32,
        bz: f32,
        r: f32,
        ybot: f32,
        ahead: f32,
        spray: f32,
    ) -> (f32, f32, f32) {
        if !ax.is_finite()
            || !az.is_finite()
            || !bx.is_finite()
            || !bz.is_finite()
            || !r.is_finite()
            || r <= 0.0
        {
            return (0.0, 0.0, 0.0);
        }
        let (dx, dz) = (bx - ax, bz - az);
        let l = (dx * dx + dz * dz).sqrt();
        if !l.is_finite() || l < 1e-5 {
            return (0.0, 0.0, 0.0);
        }
        let (ux, uz) = (dx / l, dz / l);
        let rr = r + CELL;
        let (i0, i1) = Field::range_span(ax.min(bx), ax.max(bx), rr);
        let (j0, j1) = Field::range_span(az.min(bz), az.max(bz), rr);
        let mut m = 0.0;
        let mut sw = 0.0;
        for j in j0..=j1 {
            for i in i0..=i1 {
                let (px, pz) = (i as f32 * CELL - HALF - ax, j as f32 * CELL - HALF - az);
                let t = clamp(px * ux + pz * uz, 0.0, l);
                let (ex, ez) = (px - ux * t, pz - uz * t);
                let q = (ex * ex + ez * ez).sqrt()
                    / (r * (1.0 + 0.12 * vn2(i as f32 * 0.2, j as f32 * 0.2)));
                if q >= 1.0 {
                    continue;
                }
                let k = j * N + i;
                let bot = (ybot + r * 0.6 * q * q * q).max(self.ground[k] + 0.02);
                let cur = self.ground[k] + self.h[k];
                if cur > bot {
                    let dh = cur - bot;
                    let w = dh * self.rho[k];
                    m += w;
                    sw += w * self.ambient(k, cur - dh * 0.5);
                    self.cut_cell(k, dh, 0.35);
                    self.touch(i, j);
                }
            }
        }
        if m <= 0.0 {
            return (0.0, 0.0, 0.0);
        }
        let s = sw / m;
        let m = m * AREA;
        let keep = m * spray;
        let rest = m - keep;
        let yaw = uz.datan2(ux);
        let front = rest * ahead;
        self.deposit(
            bx + ux * r * 1.35,
            bz + uz * r * 1.35,
            front,
            r * 0.35,
            r * 0.6,
            yaw,
            s,
            0.9,
            0.7,
        );
        let sd = (rest - front) * 0.5;
        for sgn in [-1.0f32, 1.0] {
            self.deposit(
                bx - uz * sgn * r * 1.4 + ux * r * 0.3,
                bz + ux * sgn * r * 1.4 + uz * r * 0.3,
                sd,
                r * 0.5,
                r * 0.28,
                yaw,
                s,
                0.8,
                0.7,
            );
        }
        (m, keep, s)
    }

    /// Slumping on active tiles. The limit follows moisture: damp walls stand, dry sand runs to
    /// 31 degrees, drowned sand to 15. Tall damp faces fail at the Culmann height.
    pub fn relax(&mut self, max_tiles: usize) -> usize {
        const MIN_TAN: f32 = 0.26;
        let rn = std::mem::take(&mut self.rough);
        let mut done = 0;
        let mut moving = 0;
        for step in 0..NT * NT {
            if done >= max_tiles {
                break;
            }
            let t = (self.cursor + step) % (NT * NT);
            if self.active[t] == 0 {
                continue;
            }
            done += 1;
            let (ti, tj) = (t % NT, t / NT);
            let mut big = 0.0f32;
            let mut wake = [0.0f32; 9];
            let (i0, j0) = ((ti * TILE).max(1), (tj * TILE).max(1));
            let (i1, j1) = (((ti + 1) * TILE).min(N - 2), ((tj + 1) * TILE).min(N - 2));
            const W: usize = TILE + 2;
            let mut sf = [0.0f32; W * W];
            let (oi, oj) = (i0 - 1, j0 - 1);
            for j in 0..(j1 - oj + 1).min(W) {
                let k = (oj + j) * N + oi;
                for i in 0..(i1 - oi + 1).min(W) {
                    sf[j * W + i] = self.ground[k + i] + self.h[k + i];
                }
            }
            for pass in 0..3 {
                let mut pb = 0.0f32;
                for j in j0..j1 {
                    for i in i0..i1 {
                        let k = j * N + i;
                        let q = (j - oj) * W + i - oi;
                        for (nk, nq, ds) in [
                            (k + 1, q + 1, 1.0f32),
                            (k + N, q + W, 1.0),
                            (k + N + 1, q + W + 1, 1.414),
                            (k + N - 1, q + W - 1, 1.414),
                        ] {
                            let d = sf[q] - sf[nq];
                            if d.abs() < CELL * ds * MIN_TAN {
                                continue;
                            }
                            let (hi, lo, hq, lq, d) = if d > 0.0 {
                                (k, nk, q, nq, d)
                            } else {
                                (nk, k, nq, q, -d)
                            };
                            let l = self.loose[hi];
                            // strength where the slope would shear: a third of the way up the step
                            let c = self.damp.idx(hi % N, hi / N);
                            let y = lerp(sf[lq], sf[hq], 0.35);
                            // a wet skin is not a wet body: only the table or standing water fills it
                            let s = if self.damp.zeta[c] > y {
                                1.0
                            } else {
                                clamp(self.own(hi, c, y) + self.ds[hi].max(0.0), 0.0, 1.0)
                            };
                            let flat = step_limit(s, l, CELL * ds);
                            if d < flat * 0.98 {
                                continue;
                            }
                            let lim = flat * rn[((hi / N) & 127) * 128 + (hi & 127)];
                            if d > lim * 1.10 && self.h[hi] > 0.02 {
                                let mv = ((d - lim * 0.90) * if ds > 1.0 { 0.30 } else { 0.45 })
                                    .min(self.h[hi] - 0.01);
                                let r = self.rho[hi];
                                let sm = self.sat(hi);
                                let h0 = self.h[lo];
                                self.h[hi] -= mv;
                                let nl = (l + 0.30).min(1.0);
                                self.add_cell(lo, mv, r, nl.max(self.loose[lo]), sm);
                                self.loose[hi] = self.loose[hi].max(0.25);
                                sf[hq] -= mv;
                                sf[lq] += self.h[lo] - h0;
                                pb = pb.max(mv);
                                let (a, b) = ((nk % N) / TILE + 1 - ti, (nk / N) / TILE + 1 - tj);
                                wake[b * 3 + a] = wake[b * 3 + a].max(mv);
                            }
                        }
                    }
                }
                big = big.max(pb);
                if pb < 3e-3 || pass == 2 {
                    break;
                }
            }
            // Culmann: a cut face taller than 4c/(rho g) tan(45 + phi/2) lets go as a slab
            const ST: usize = 13;
            for j in (j0.max(ST)..j1.min(N - ST - 1)).step_by(2) {
                for i in (i0.max(ST)..i1.min(N - ST - 1)).step_by(2) {
                    let k = j * N + i;
                    let y = self.ground[k] + self.h[k];
                    for nk in [k - ST, k + ST, k - ST * N, k + ST * N] {
                        let d = y - self.ground[nk] - self.h[nk];
                        if d > 0.16 {
                            let c = self.damp.idx(i, j);
                            let s = self.own(k, c, y - 0.6 * d);
                            if d > 0.45 * cohesion(s) + 0.05 && self.loose[k] < 0.5 {
                                for a in 0..2 {
                                    for b in 0..2 {
                                        self.loose[k + a + b * N] = 0.8;
                                    }
                                }
                                big = big.max(1e-3);
                                break;
                            }
                        }
                    }
                }
            }
            if big > 1e-5 {
                self.dirty[t] = 3;
                self.rebed[t] = 1;
                self.worked[t] = 1;
                moving += 1;
                for q in 0..9 {
                    if q != 4 && wake[q] > 0.0 {
                        let (x, y) = (ti + q % 3, tj + q / 3);
                        if x >= 1 && y >= 1 && x <= NT && y <= NT {
                            let n = (y - 1) * NT + x - 1;
                            self.dirty[n] = 3;
                            self.active[n] = 1;
                            self.worked[n] = 1;
                            self.rebed[n] = 1;
                            self.moist[n] = 1;
                        }
                    }
                }
            } else {
                self.active[t] = 0;
            }
            if done >= max_tiles {
                self.cursor = (t + 1) % (NT * NT);
            }
        }
        self.rough = rn;
        moving
    }

    /// Moisture offsets fade: fast where the sand below is full, slowly where it must dry in air.
    pub fn soak(&mut self, dt: f32, phase: usize, every: usize) {
        for t in (phase..NT * NT).step_by(every) {
            if self.moist[t] == 0 {
                continue;
            }
            let (ti, tj) = (t % NT, t / NT);
            let mut left = false;
            for cj in 0..TILE / R {
                for ci in 0..TILE / R {
                    let (i0, j0) = (ti * TILE + ci * R, tj * TILE + cj * R);
                    let c = self.damp.idx(i0, j0);
                    let (tb, sk, zt) = (self.damp.table[c], self.damp.skin[c], self.damp.zeta[c]);
                    for j in j0..j0 + R {
                        for i in i0..i0 + R {
                            let k = j * N + i;
                            let d = self.ds[k];
                            if d == 0.0 {
                                continue;
                            }
                            let y = self.ground[k] + self.h[k];
                            let tau = if zt > y + 0.002 {
                                0.35
                            } else {
                                let s = if d < 0.0 {
                                    self.ret(y - tb)
                                } else {
                                    self.ret(y - tb).max(sk)
                                };
                                if d < 0.0 {
                                    lerp(60.0, 2.6, smooth(0.35, 0.9, s))
                                } else {
                                    lerp(150.0, 14.0, s)
                                }
                            };
                            let n = d * (1.0 / (1.0 + dt / tau));
                            self.ds[k] = if n.abs() < 0.012 { 0.0 } else { n };
                            left |= self.ds[k] != 0.0;
                        }
                    }
                }
            }
            self.dirty[t] = 3;
            // drying or soaking can undo a steep face
            if self.worked[t] != 0 {
                self.active[t] = 1;
            }
            if !left {
                self.moist[t] = 0;
            }
        }
    }

    /// Moving water works the sand it covers. `load` holds the smoothing rate (m2/s) and the
    /// pick-up rate (m/s) per coarse cell, `susp` the suspended sand in kg/m2. The beach profile
    /// is taken as what these waves already maintain, so only sand standing above it is picked up,
    /// and settling sand prefers the hollows below it.
    pub fn wash(
        &mut self,
        dt: f32,
        phase: usize,
        every: usize,
        smooth_k: &[f32],
        pick: &[f32],
        susp: &mut [f32],
    ) {
        for t in (phase..NT * NT).step_by(every) {
            if self.worked[t] == 0 {
                continue;
            }
            let (ti, tj) = (t % NT, t / NT);
            let mut wet = false;
            for cj in 0..TILE / R {
                for ci in 0..TILE / R {
                    wet |= smooth_k[self.damp.idx(ti * TILE + ci * R, tj * TILE + cj * R)] > 0.0;
                }
            }
            if !wet {
                continue;
            }
            let (i0, j0) = ((ti * TILE).max(1), (tj * TILE).max(1));
            let (i1, j1) = (((ti + 1) * TILE).min(N - 2), ((tj + 1) * TILE).min(N - 2));
            // bed load creeping downhill: pairwise, so nothing is lost
            for _ in 0..2 {
                for j in j0..j1 {
                    for i in i0..i1 {
                        let k = j * N + i;
                        let c = self.damp.idx(i, j);
                        let a = smooth_k[c] * (dt * 0.5 / AREA);
                        if a <= 0.0 {
                            continue;
                        }
                        let y = self.ground[k] + self.h[k];
                        let zt = self.damp.zeta[c];
                        let sub = smooth(0.012, -0.004, y - zt); // sand well above the water is not worked
                        if sub <= 0.0 {
                            continue;
                        }
                        let a = a.min(0.22) * sub;
                        for nk in [k + 1, k + N] {
                            // relax the departure from the beach profile, not the beach itself
                            let d = self.h[k] - self.h[nk];
                            let mv = d * a;
                            if mv.abs() < 1e-6 {
                                continue;
                            }
                            let (hi, lo, mv) = if mv > 0.0 { (k, nk, mv) } else { (nk, k, -mv) };
                            let r = self.rho[hi];
                            let h = self.h[lo];
                            self.h[hi] -= mv;
                            self.rho[lo] = (h * self.rho[lo] + mv * r) / (h + mv);
                            self.h[lo] = h + mv;
                        }
                    }
                }
            }
            let mut rough = 0.0f32;
            for cj in 0..TILE / R {
                for ci in 0..TILE / R {
                    let (a0, b0) = (ti * TILE + ci * R, tj * TILE + cj * R);
                    let c = self.damp.idx(a0, b0);
                    let zt = self.damp.zeta[c];
                    let (e, cw) = (pick[c] * dt, susp[c]);
                    // lift
                    let mut took = 0.0;
                    let mut low = 0.0;
                    for j in b0..b0 + R {
                        for i in a0..a0 + R {
                            let k = j * N + i;
                            let ex = self.h[k] - BASE;
                            rough = rough.max(ex.abs());
                            let y = self.ground[k] + self.h[k];
                            if y > zt + 0.015 {
                                continue;
                            }
                            if ex > 0.0 && e > 0.0 {
                                let q = (e * smooth(0.0, 0.02, ex)).min(ex);
                                took += q * self.rho[k];
                                self.h[k] -= q;
                                self.loose[k] = lerp(self.loose[k], 0.1, 0.05);
                            }
                            low += (-ex).max(0.0) + 0.0004;
                        }
                    }
                    let n = (R * R) as f32;
                    // settle: about 25 mm/s through the water, faster into hollows
                    let deep = (zt - self.ground[b0 * N + a0] - self.h[b0 * N + a0]).max(0.02);
                    let mut give =
                        cw * (1.0 - (-dt * 0.025 / deep).dexp()) * if e > 0.0 { 0.45 } else { 1.0 };
                    if low <= 0.0 {
                        give = 0.0;
                    }
                    if give > 0.0 {
                        let u = give * n / (low * RHO_SET);
                        for j in b0..b0 + R {
                            for i in a0..a0 + R {
                                let k = j * N + i;
                                let ex = self.h[k] - BASE;
                                if self.ground[k] + self.h[k] <= zt + 0.015 {
                                    let dh = ((-ex).max(0.0) + 0.0004) * u;
                                    let h = self.h[k];
                                    self.rho[k] = (h * self.rho[k] + dh * RHO_SET) / (h + dh);
                                    self.h[k] = h + dh;
                                }
                            }
                        }
                    }
                    susp[c] = cw - give + took / n;
                }
            }
            for j in j0..j1 {
                for i in i0..i1 {
                    let k = j * N + i;
                    let c = self.damp.idx(i, j);
                    if smooth_k[c] > 0.0 && self.damp.zeta[c] > self.ground[k] + self.h[k] {
                        // water lays grains tight again
                        self.loose[k] *= 0.96;
                        self.rho[k] += 0.0;
                    }
                }
            }
            self.dirty[t] = 3;
            self.active[t] = 1;
            self.rebed[t] = 1;
            if rough < 0.0008 {
                self.worked[t] = 0;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn range_rejects_non_finite_and_negative_radius() {
        for (x, r) in [
            (f32::NAN, 1.0),
            (0.0, f32::NAN),
            (f32::NAN, f32::NAN),
            (f32::INFINITY, 1.0),
            (f32::NEG_INFINITY, 1.0),
            (0.0, f32::INFINITY),
            (0.0, f32::NEG_INFINITY),
            (f32::INFINITY, f32::INFINITY),
            (f32::NEG_INFINITY, f32::INFINITY),
            (0.0, -0.01),
            (0.0, -10.0),
        ] {
            let (a, b) = Field::range(x, r);
            assert!(
                a > b,
                "expected empty range for ({x:?}, {r:?}), got ({a}, {b})"
            );
            assert_eq!((a, b), (1, 0), "unexpected sentinel for ({x:?}, {r:?})");
        }
    }

    #[test]
    fn range_rejects_far_outside_coordinates() {
        for (x, r) in [
            (1e10, 1.0),
            (-1e10, 1.0),
            (f32::MAX, 1.0),
            (f32::MIN, 1.0),
            (HALF, 0.0),
            (HALF, CELL),
            (-HALF, 0.0),
            (HALF - CELL, 0.0),
        ] {
            let (a, b) = Field::range(x, r);
            assert!(
                a > b,
                "expected empty range for ({x:?}, {r:?}), got ({a}, {b})"
            );
            assert_eq!((a, b), (1, 0), "unexpected sentinel for ({x:?}, {r:?})");
        }
    }

    #[test]
    fn range_preserves_interior_and_boundary_spans() {
        let mid = N / 2;
        assert_eq!(Field::range(0.0, 0.0), (mid, mid));

        let (a, b) = Field::range(0.0, 0.25);
        assert_eq!((a, b), (mid - 20, mid + 20));

        // Grazing the left interior border (cell 1) and right interior border (cell N - 2).
        let (la, lb) = Field::range(-HALF, CELL);
        assert_eq!((la, lb), (1, 1));
        let (ra, rb) = Field::range(HALF, 2.0 * CELL);
        assert_eq!((ra, rb), (N - 2, N - 2));

        // Straddling the entire domain clamps to [1, N - 2].
        assert_eq!(Field::range(0.0, HALF * 2.0), (1, N - 2));
        // Partial overlap on each side stays clamped without emitting empty.
        assert_eq!(Field::range(-HALF - 0.5, 1.0), (1, 40));
        assert_eq!(Field::range(HALF + 0.5, 1.0), (N - 40, N - 2));
    }

    #[test]
    fn plough_handles_span_crossing_grid_and_non_finite_inputs() {
        let mut field = Field::new(16, 16, -1.0);
        let mid = N / 2;
        for j in (mid - 4)..=(mid + 4) {
            for i in (mid - 4)..=(mid + 4) {
                field.h[j * N + i] = 0.5;
            }
        }

        // Non-finite or negative radius returns zero cleanly.
        assert_eq!(field.plough(0.0, 0.0, f32::INFINITY, 0.0, 0.25, 0.0, 0.5, 0.0), (0.0, 0.0, 0.0));
        assert_eq!(field.plough(f32::NAN, 0.0, 1.0, 0.0, 0.25, 0.0, 0.5, 0.0), (0.0, 0.0, 0.0));
        assert_eq!(field.plough(0.0, 0.0, 1.0, 0.0, -0.25, 0.0, 0.5, 0.0), (0.0, 0.0, 0.0));

        // Segment starting inside and ending far outside must still carve the interior patch.
        let (removed, _, _) = field.plough(0.0, 0.0, 1e10, 0.0, 0.25, 0.0, 0.5, 0.0);
        assert!(
            removed > 0.0,
            "expected plough spanning [0, 1e10] to carve center mound, got {removed}"
        );

        // Restore mound and test segment straddling [-1e10, 1e10].
        for j in (mid - 4)..=(mid + 4) {
            for i in (mid - 4)..=(mid + 4) {
                field.h[j * N + i] = 0.5;
            }
        }
        let (removed2, _, _) = field.plough(-1e10, 0.0, 1e10, 0.0, 0.25, 0.0, 0.5, 0.0);
        assert!(
            removed2 > 0.0,
            "expected plough spanning [-1e10, 1e10] to carve center mound, got {removed2}"
        );
    }

    #[test]
    fn plough_zero_radius_is_noop_without_nan_carve() {
        let mut field = Field::new(16, 16, -1.0);
        let mid = N / 2;
        for j in (mid - 2)..=(mid + 2) {
            for i in (mid - 2)..=(mid + 10) {
                field.h[j * N + i] = 0.5;
            }
        }

        let out = field.plough(0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.5, 0.0);
        assert_eq!(out, (0.0, 0.0, 0.0), "zero-radius plough must be a no-op");
        for j in (mid - 2)..=(mid + 2) {
            for i in (mid - 2)..=(mid + 10) {
                assert_eq!(
                    field.h[j * N + i],
                    0.5,
                    "zero-radius plough must not carve cell ({i}, {j}) to bedrock via 0/0 NaN"
                );
            }
        }
    }
}
