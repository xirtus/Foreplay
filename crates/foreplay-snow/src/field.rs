//! Persistent heightfield snow. Each column stores bedrock height, snow depth, density and
//! looseness (0 = bonded, 1 = freshly broken). Every operator conserves mass = depth * density.
use crate::util::*;

pub const TILE: usize = 32;

/// The square the field covers: `gn` cells a side, `nt` tiles a side, metres from the middle to the edge.
#[derive(Clone, Copy, Debug)]
pub struct Grid {
    pub gn: usize,
    pub cell: f32,
    pub half: f32,
    pub nt: usize,
    pub area: f32,
    /// Cell size against the browser version's 2 cm. Noise that shapes a cut or a pile is written for
    /// 2 cm cells; stepping it by this keeps every form its size however fine the grid is.
    pub u: f32,
}
impl Grid {
    pub fn new(gn: usize, cell: f32) -> Grid {
        Grid {
            gn,
            cell,
            half: gn as f32 * cell * 0.5,
            nt: gn / TILE,
            area: cell * cell,
            u: cell / 0.02,
        }
    }
    pub fn inside(&self, x: f32, z: f32) -> bool {
        x.abs() < self.half - 0.1 && z.abs() < self.half - 0.1
    }
    #[inline(always)]
    fn range(&self, x: f32, r: f32) -> (usize, usize) {
        let a = ((x - r + self.half) / self.cell).floor().max(1.0) as usize;
        let b = (((x + r + self.half) / self.cell).ceil().max(0.0) as usize).min(self.gn - 2);
        (a, b)
    }
}

#[derive(Debug)]
pub struct Field {
    pub g: Grid,
    pub ground: Vec<f32>,
    pub h: Vec<f32>,
    pub rho: Vec<f32>,
    pub loose: Vec<f32>,
    pub dirty: Vec<u8>,
    pub active: Vec<u8>,
    pub staging: Vec<f32>,
    pub temp: f32,
    pub lost: f64,
    seq: u32,
    cursor: usize,
    rough: Vec<f32>,
    /// tiles that differ from untouched ground, so that a new scene only restores those
    pub(crate) used: Vec<u8>,
    ready: bool,
    /// sweeps of slumping per frame, and whether tiles are shared out over the processor's cores
    pub passes: usize,
    pub parallel: bool,
    fresh: f32,
    /// How fast the weather works on the snow; 0 leaves it as it lies (see [`crate::melt`]).
    pub thaw: f32,
    /// Share of each cell's mass that is water, and its crust of refrozen water. Empty until something melts.
    pub liq: Vec<f32>,
    pub ice: Vec<f32>,
    /// Melt water that left the snow at each cell and waits for [`Field::take_meltwater`], kg/m2.
    pub(crate) runoff: Vec<f32>,
    /// kg of melt water that ran out of the snow
    pub drained: f64,
    /// Discs (x, z, radius) that keep the weather off the snow under them, such as an igloo.
    pub shade: Vec<(f32, f32, f32)>,
    pub(crate) dried: bool,
    pub(crate) sweep: crate::melt::Sweep,
}

/// Snow properties at an air temperature in Celsius (see research.md for sources).
#[derive(Clone, Copy, Debug)]
pub struct Props {
    pub fresh_rho: f32,
    pub cohesion: f32,   // 0..1, how well it packs
    pub repose_tan: f32, // tangent of the angle of repose for loose snow
    pub wet: f32,
}
pub fn props(t: f32) -> Props {
    // Repose fit for ice grains: 27.84 + 0.92e23 exp(-1.15 eV / kT) degrees, capped at 50.
    let k = 8.617e-5_f64 * (t.min(-1.0) as f64 + 273.15);
    let deg = (27.84 + 0.92e23 * libm::exp(-1.15 / k)).min(50.0) as f32; // aged grains hold steeper in a small funnel; big fresh piles do not
    let deg = if t > 0.0 {
        lerp(deg, 40.0, clamp(t / 2.0, 0.0, 1.0))
    } else {
        deg
    };
    let coh = if t <= -2.0 {
        smooth(-19.0, -2.0, t)
    } else {
        lerp(1.0, 0.72, clamp((t + 2.0) / 4.0, 0.0, 1.0))
    };
    Props {
        fresh_rho: if t < -2.0 {
            lerp(70.0, 160.0, clamp((t + 18.0) / 16.0, 0.0, 1.0))
        } else {
            lerp(160.0, 380.0, clamp((t + 2.0) / 4.0, 0.0, 1.0))
        },
        cohesion: coh,
        repose_tan: deg.to_radians().dtan(),
        wet: clamp((t + 1.0) / 3.0, 0.0, 1.0),
    }
}
/// Density that carries a pressure (kPa): inverse of a power fit through hand-hardness means.
pub fn rho_for_pressure(kpa: f32) -> f32 {
    (180.0 * (kpa.max(0.5) / 26.0).dpowf(1.0 / 3.2)).min(620.0)
}

/// Undisturbed ground, also mirrored in GLSL for the land beyond the simulated square.
pub fn walkway(x: f32, z: f32) -> f32 {
    // signed distance to the buried stone path: from the cabin door (-7, -11) curving to (-3, 1)
    let t = clamp((z + 11.0) / 12.0, 0.0, 1.0);
    let cx = -7.0 + 4.0 * t * t * (3.0 - 2.0 * t);
    let d = (x - cx).abs() - 0.72;
    let e = (z + 5.0).abs() - 6.0;
    d.max(e)
}
pub fn ground_at(x: f32, z: f32) -> f32 {
    let hills = fbm2(x * 0.045 + 5.0, z * 0.045 - 2.0, 3) * 2.2;
    let flat = smooth(6.0, 24.0, (x * x + z * z).sqrt());
    let mut g = hills * (0.12 + 0.88 * flat) + fbm2(x * 0.4, z * 0.4, 3) * 0.07;
    // a ridge along the north east
    let q = (x * 0.66 - z * 0.75) - 9.5;
    g += 1.15 * (-(q * q) / 9.0).dexp() * smooth(-14.0, -2.0, x + z * 0.4 + 6.0);
    let w = walkway(x, z);
    let base = hills * (0.12 + 0.88 * flat);
    let k = smooth(1.2, 0.0, w);
    g = lerp(g, base - 0.02, k);
    g + stone(x, z)
}
/// Slate flags with sunken joints; the snow above them lies smooth.
pub fn stone(x: f32, z: f32) -> f32 {
    if walkway(x, z) >= 0.0 {
        return 0.0;
    }
    let (row, fz) = ((z / 0.46).floor(), (z / 0.46).rem_euclid(1.0));
    let off = h2(row as i32, 3) * 0.5;
    let sx = x / 0.62 + off;
    let fx = sx.rem_euclid(1.0);
    let e = fx.min(1.0 - fx).min(fz.min(1.0 - fz) * 0.75);
    0.018 * smooth(0.02, 0.07, e) + 0.01 * h2(sx.floor() as i32, row as i32)
}
/// Undisturbed snow depth.
pub fn depth_at(x: f32, z: f32) -> f32 {
    let base = 0.40 + 0.10 * fbm2(x * 0.16, z * 0.16, 3);
    let powder = smooth(3.0, 9.0, -x * 0.35 + z * 0.9) * 0.26; // deep meadow to the south
    let drift = 0.16 * smooth(0.1, 0.7, fbm2(x * 0.33 + 4.0, z * 0.13, 3) + 0.25);
    let ripple = 0.010
        * vn2(x * 1.1 + 0.6 * vn2(z, x), z * 5.0 + vn2(x * 1.3, z) * 1.4)
        * smooth(-2.0, 8.0, x);
    let w = walkway(x, z);
    let d = base + powder + drift + ripple + 0.006 * vn2(x * 3.0, z * 3.0);
    lerp(d, 0.34 + 0.03 * vn2(x * 0.8, z * 0.8), smooth(0.8, -0.2, w)).max(0.12) - stone(x, z)
}
/// Wind crust strength, 0..1, on the ridge.
pub fn crust_at(x: f32, z: f32) -> f32 {
    let q = (x * 0.66 - z * 0.75) - 8.6;
    smooth(3.4, 1.6, q.abs()) * smooth(-9.0, -3.0, x + z * 0.4 + 2.0)
}

#[derive(Clone, Copy, Debug, Default)]
pub struct StampOut {
    pub sink: f32,
    pub depth: f32,
    pub mass: f32,
    pub broke: f32,
}

impl Field {
    pub fn new(g: Grid) -> Field {
        let Grid { gn, nt, .. } = g;
        let n = gn * gn;
        Field {
            g,
            ground: vec![0.0; n],
            h: vec![0.0; n],
            rho: vec![0.0; n],
            loose: vec![0.0; n],
            dirty: vec![1; nt * nt],
            active: vec![0; nt * nt],
            staging: vec![0.0; TILE * TILE * 4],
            temp: -3.0,
            lost: 0.0,
            seq: 0,
            cursor: 0,
            rough: Vec::new(),
            used: vec![0; nt * nt],
            ready: false,
            passes: 3,
            parallel: false,
            fresh: 0.0,
            thaw: 0.0,
            liq: Vec::new(),
            ice: Vec::new(),
            runoff: Vec::new(),
            drained: 0.0,
            shade: Vec::new(),
            dried: false,
            sweep: Default::default(),
        }
    }
    /// Untouched ground and snow for one tile. The slow terms are worked out on a lattice of 4 cells.
    fn fresh_tile(g: Grid, t: usize, o: &mut [[f32; TILE * TILE]; 3]) {
        let Grid {
            gn, cell, half, nt, ..
        } = g;
        const L: usize = TILE / 4 + 1;
        let (ti, tj) = ((t % nt) * TILE, (t / nt) * TILE);
        let at = |i: usize| i as f32 * cell - half;
        let mut lat = [[0.0f32; L * L]; 2];
        for b in 0..L {
            for a in 0..L {
                let (x, z) = (at((ti + a * 4).min(gn - 4)), at((tj + b * 4).min(gn - 4)));
                lat[0][b * L + a] = ground_at(x, z);
                lat[1][b * L + a] = depth_at(x, z);
            }
        }
        for j in 0..TILE {
            for i in 0..TILE {
                let (x, z) = (at(ti + i), at(tj + j));
                let k = j * TILE + i;
                if (i % 4 == 0 && j % 4 == 0) || walkway(x, z) < 0.1 {
                    o[0][k] = ground_at(x, z);
                    o[1][k] = depth_at(x, z);
                } else {
                    let (u, v) = ((i & 3) as f32 * 0.25, (j & 3) as f32 * 0.25);
                    let q = (j / 4) * L + i / 4;
                    for c in 0..2 {
                        let a = &lat[c];
                        o[c][k] = lerp(lerp(a[q], a[q + 1], u), lerp(a[q + L], a[q + L + 1], u), v);
                    }
                }
                o[2][k] = crust_at(x, z) * 0.6;
            }
        }
    }
    /// Back to untouched snow at `temp`. After the first time only the tiles that changed are made again.
    pub fn reset(&mut self, temp: f32) {
        self.temp = temp;
        self.lost = 0.0;
        self.drained = 0.0;
        (self.liq, self.ice, self.dried) = (Vec::new(), Vec::new(), false);
        self.runoff = Vec::new();
        self.sweep = Default::default();
        let p = props(temp);
        let Grid { gn, nt, .. } = self.g;
        self.active.iter_mut().for_each(|d| *d = 0);
        // dirty 1: snow moved here. 3: restored, goes to the picture at once. 2: only the density of
        // untouched snow differs, that can wait its turn
        let same = p.fresh_rho == self.fresh;
        self.fresh = p.fresh_rho;
        let was = |f: &Field, t: usize| !f.ready || f.used[t] != 0 || f.dirty[t] == 1;
        let todo: Vec<usize> = (0..nt * nt).filter(|&t| was(self, t) || !same).collect();
        let (g, c) = (self.g, Cells::of(self));
        each(self.parallel && todo.len() > 32, &todo, |&t| {
            #[allow(clippy::redundant_locals)]
            let c = c; // take the whole struct: it is what may cross threads, not its bare pointers
            let mut o = [[0.0f32; TILE * TILE]; 3];
            Field::fresh_tile(g, t, &mut o);
            for j in 0..TILE {
                let k = ((t / nt) * TILE + j) * gn + (t % nt) * TILE;
                for i in 0..TILE {
                    let q = j * TILE + i;
                    // SAFETY: every tile is listed once and owns its cells, so no other worker writes them.
                    unsafe {
                        *c.ground.add(k + i) = o[0][q];
                        *c.h.add(k + i) = o[1][q];
                        *c.rho.add(k + i) = lerp(p.fresh_rho, 260.0, o[2][q]);
                        *c.loose.add(k + i) = 0.0;
                    }
                }
            }
        });
        for t in todo {
            self.dirty[t] = if was(self, t) || self.dirty[t] == 3 {
                3
            } else {
                2
            };
            self.used[t] = 0;
        }
        self.ready = true;
    }
    #[inline(always)]
    pub fn touch(&mut self, i: usize, j: usize) {
        let t = (j / TILE) * self.g.nt + i / TILE;
        self.dirty[t] = 1;
        self.active[t] = 1;
    }
    pub fn pack_tile(&mut self, t: usize) {
        let Grid { gn, nt, .. } = self.g;
        let (ti, tj) = (t % nt, t / nt);
        let mut o = 0;
        for j in tj * TILE..(tj + 1) * TILE {
            for i in ti * TILE..(ti + 1) * TILE {
                let k = j * gn + i;
                self.staging[o] = self.ground[k] + self.h[k];
                self.staging[o + 1] = self.h[k];
                self.staging[o + 2] = self.rho[k] * (1.0 / 917.0);
                self.staging[o + 3] = self.loose[k];
                o += 4;
            }
        }
        self.used[t] |= (self.dirty[t] == 1) as u8;
        self.dirty[t] = 0;
    }
    pub(crate) fn bil(&self, a: &[f32], x: f32, z: f32) -> f32 {
        let Grid { gn, cell, half, .. } = self.g;
        let fx = clamp((x + half) / cell, 0.0, (gn - 2) as f32);
        let fz = clamp((z + half) / cell, 0.0, (gn - 2) as f32);
        let (i, j) = (fx as usize, fz as usize);
        let (u, v) = (fx - i as f32, fz - j as f32);
        let k = j * gn + i;
        lerp(
            lerp(a[k], a[k + 1], u),
            lerp(a[k + gn], a[k + gn + 1], u),
            v,
        )
    }
    pub fn ground_h(&self, x: f32, z: f32) -> f32 {
        self.bil(&self.ground, x, z)
    }
    pub fn depth(&self, x: f32, z: f32) -> f32 {
        self.bil(&self.h, x, z)
    }
    pub fn surf(&self, x: f32, z: f32) -> f32 {
        self.bil(&self.ground, x, z) + self.bil(&self.h, x, z)
    }
    pub fn density(&self, x: f32, z: f32) -> f32 {
        self.bil(&self.rho, x, z)
    }
    pub fn looseness(&self, x: f32, z: f32) -> f32 {
        self.bil(&self.loose, x, z)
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
        for (h, r) in self.h.iter().zip(self.rho.iter()) {
            s += (*h * *r) as f64;
        }
        s * self.g.area as f64
    }
    #[inline(always)]
    fn add_cell(&mut self, k: usize, dh: f32, rho: f32, loose: f32) {
        let h = self.h[k];
        let nh = h + dh;
        if nh > 1e-6 {
            self.rho[k] = (h * self.rho[k] + dh * rho) / nh;
            let w = clamp(dh / 0.004, 0.0, 1.0);
            self.loose[k] = self.loose[k].max(loose * w).min(1.0);
            self.h[k] = nh;
        }
    }

    /// Spread `mass` kg as an oriented, lumpy Gaussian. Returns false if it fell off the map.
    pub fn deposit(
        &mut self,
        x: f32,
        z: f32,
        mass: f32,
        sx: f32,
        sz: f32,
        yaw: f32,
        rho: f32,
        loose: f32,
        lump: f32,
    ) -> bool {
        let Grid {
            gn,
            cell,
            half,
            area,
            u: gu,
            ..
        } = self.g;
        if mass <= 0.0 {
            return true;
        }
        if !self.g.inside(x, z) {
            self.lost += mass as f64;
            return false;
        }
        let (sx, sz) = (sx.max(cell * 0.6), sz.max(cell * 0.6));
        let r = sx.max(sz) * 2.4;
        let (i0, i1) = self.g.range(x, r);
        let (j0, j1) = self.g.range(z, r);
        let (c, s) = (yaw.dcos(), yaw.dsin());
        self.seq = self.seq.wrapping_add(1);
        let sq = (self.seq % 4096) as i32; // a new pattern every time, or repeated deposits grow spires
        let w = |i: usize, j: usize| {
            let (dx, dz) = (i as f32 * cell - half - x, j as f32 * cell - half - z);
            let (a, b) = ((dx * c + dz * s) / sx, (-dx * s + dz * c) / sz);
            let q = a * a + b * b;
            if q > 5.6 {
                0.0
            } else {
                (-0.5 * q).dexp()
                    * (1.0
                        + lump
                            * (h3(i as i32 / 2, j as i32 / 2, sq) * 1.2 - 0.6
                                + vn2(
                                    i as f32 * gu * 0.23 + sq as f32 * 3.7,
                                    j as f32 * gu * 0.23,
                                )))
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
        let k0 = mass / (rho * area * tot);
        for j in j0..=j1 {
            for i in i0..=i1 {
                let dh = w(i, j) * k0;
                if dh > 0.0 {
                    self.add_cell(j * gn + i, dh, rho, loose);
                    self.touch(i, j);
                }
            }
        }
        true
    }

    /// One boot print. Compacts the column under the sole to the density that carries the load,
    /// shoves a share sideways into a broken rim and keeps the tread. Mass conserving.
    pub fn stamp_foot(
        &mut self,
        x: f32,
        z: f32,
        yaw: f32,
        len: f32,
        wid: f32,
        kpa: f32,
        seed: u32,
    ) -> StampOut {
        let Grid {
            gn,
            cell,
            half,
            area,
            u: gu,
            ..
        } = self.g;
        let p = self.props_at(x, z);
        let depth = self.depth(x, z);
        let g = self.ground_h(x, z);
        let rho0 = self.density(x, z).max(30.0);
        let crust = crust_at(x, z) * (1.0 - self.looseness(x, z)) * smooth(-0.5, -4.0, self.temp);
        // a night's frost on wet snow carries as well as wind crust does
        let frost = self.glaze(x, z) * (1.0 - self.looseness(x, z)) * smooth(0.5, -1.0, self.temp);
        let crust = crust.max(frost);
        let mut out = StampOut {
            depth,
            ..Default::default()
        };
        let hold = crust * 70.0 > kpa; // the crust carries a soft step
        let rho_f = if hold {
            rho0 * 1.06
        } else {
            rho_for_pressure(kpa * 1.35)
        }
        .max(rho0 * 1.02)
        .min(640.0);
        out.broke = if crust > 0.25 && !hold { crust } else { 0.0 };
        let hc = depth * rho0 / rho_f;
        let sole = g + hc;
        out.sink = depth - hc;
        if depth < 0.004 {
            return out;
        }
        let (s, c) = (yaw.dsin(), yaw.dcos());
        let reach = len * 0.5 + 0.12;
        let (i0, i1) = self.g.range(x, reach);
        let (j0, j1) = self.g.range(z, reach);
        let mut moved = 0.0f32;
        let side = 0.075 + 0.07 * p.cohesion;
        let sd = |dx: f32, dz: f32| {
            // sole outline: two joined discs, waist in the middle
            let a = dx * s + dz * c; // along
            let b = dx * c - dz * s; // across
            let t = clamp(a / (len * 0.5), -1.0, 1.0);
            let hw = wid * 0.5 * (1.0 + 0.10 * t - 0.16 * (-(t + 0.15) * (t + 0.15) * 14.0).dexp());
            let l = len * 0.5 - hw;
            let ca = clamp(a, -l, l);
            (((a - ca) * (a - ca) + b * b).sqrt() - hw, a, b)
        };
        for j in j0..=j1 {
            for i in i0..=i1 {
                let (dx, dz) = (i as f32 * cell - half - x, j as f32 * cell - half - z);
                let (d, a, b) = sd(dx, dz);
                let cov = clamp(0.5 - d / (cell * 1.1), 0.0, 1.0);
                if cov <= 0.0 {
                    continue;
                }
                let k = j * gn + i;
                // lugs: chevrons on the ball, bars on the heel
                let lug = if a < -len * 0.18 {
                    ((a * 95.0).dsin() > 0.1) as i32 as f32
                } else {
                    (((a - b.abs() * 0.7) * 95.0).dsin() > 0.0) as i32 as f32
                };
                let tilt = 0.012 * (a / len);
                let want = (sole + lug * 0.010 - tilt).max(self.ground[k] + 0.004);
                let cur = self.ground[k] + self.h[k];
                let new = lerp(cur, cur.min(want), cov);
                if new < cur - 1e-5 {
                    let h0 = self.h[k];
                    let m = h0 * self.rho[k];
                    let mv = m * side * cov;
                    moved += mv;
                    let h1 = (new - self.ground[k]).max(0.002);
                    self.rho[k] = (m - mv) / h1;
                    self.h[k] = h1;
                    self.loose[k] *= 0.3;
                    if out.broke > 0.0 && !self.ice.is_empty() {
                        self.ice[k] = 0.0;
                    }
                    // what cannot be compressed any further goes to the rim too
                    if self.rho[k] > 720.0 {
                        let extra = (self.rho[k] - 720.0) * h1;
                        self.rho[k] = 720.0;
                        moved += extra;
                    }
                    self.touch(i, j);
                }
            }
        }
        // broken rim collar, ragged with noise, heavier at the toe
        let rimw = 0.055 + 0.02 * p.cohesion;
        let sdn = seed as i32;
        let wgt = |i: usize, j: usize| {
            let (dx, dz) = (i as f32 * cell - half - x, j as f32 * cell - half - z);
            let (d, a, _) = sd(dx, dz);
            if d < cell * 0.4 || d > rimw * 2.0 {
                return 0.0;
            }
            let q = (d - rimw * 0.55) / (rimw * 0.5);
            let n = 0.6
                + 0.55 * h3(i as i32 / 2, j as i32 / 2, sdn)
                + 0.75 * vn2(i as f32 * gu * 0.31 + seed as f32, j as f32 * gu * 0.31);
            (-q * q).dexp() * n.max(0.02) * (1.0 + 0.5 * a / len)
        };
        let mut tot = 0.0;
        for j in j0..=j1 {
            for i in i0..=i1 {
                tot += wgt(i, j);
            }
        }
        if tot > 0.0 && moved > 0.0 {
            let rr = lerp(rho0, 230.0, 0.45);
            for j in j0..=j1 {
                for i in i0..=i1 {
                    let w = wgt(i, j);
                    if w > 0.0 {
                        self.add_cell(j * gn + i, moved * w / (tot * rr), rr, 0.8);
                        self.touch(i, j);
                    }
                }
            }
        }
        out.mass = moved * area;
        out
    }

    /// Cut everything above an ellipsoidal bowl (a hand, a shovel tip, a blast). Returns kg removed.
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
        let Grid {
            gn,
            cell,
            half,
            area,
            u: gu,
            ..
        } = self.g;
        let r = rx.max(rz) + cell;
        let (i0, i1) = self.g.range(x, r);
        let (j0, j1) = self.g.range(z, r);
        let (c, s) = (yaw.dcos(), yaw.dsin());
        let mut m = 0.0;
        for j in j0..=j1 {
            for i in i0..=i1 {
                let (dx, dz) = (i as f32 * cell - half - x, j as f32 * cell - half - z);
                let (a, b) = ((dx * c - dz * s) / rx, (dx * s + dz * c) / rz);
                let n = 1.0
                    + rough
                        * (0.35 * vn2(i as f32 * gu * 0.35, j as f32 * gu * 0.35 + y * 9.0)
                            + 0.3 * (h2(i as i32, j as i32) - 0.5));
                let q = (a * a + b * b) * n;
                if q >= 1.0 {
                    continue;
                }
                let k = j * gn + i;
                let bot = (y - ry * (1.0 - q).sqrt()).max(self.ground[k]);
                let cur = self.ground[k] + self.h[k];
                if cur > bot {
                    let dh = cur - bot;
                    m += dh * self.rho[k];
                    self.h[k] -= dh;
                    self.loose[k] = self.loose[k].max(0.32);
                    self.touch(i, j);
                }
            }
        }
        m * area
    }
    /// Cut a rectangle down to `ybot` (or to the ground plus `clear` when `ybot` is below it),
    /// with edges that wander. Used by the shovel and by plough blades. Returns kg removed.
    pub fn carve_quad(
        &mut self,
        x: f32,
        z: f32,
        yaw: f32,
        hw: f32,
        hl: f32,
        ybot: f32,
        clear: f32,
        wander: f32,
    ) -> f32 {
        let Grid {
            gn,
            cell,
            half,
            area,
            ..
        } = self.g;
        let r = hw + hl + 0.08;
        let (i0, i1) = self.g.range(x, r);
        let (j0, j1) = self.g.range(z, r);
        let (c, s) = (yaw.dcos(), yaw.dsin());
        let mut m = 0.0;
        for j in j0..=j1 {
            for i in i0..=i1 {
                let (wx, wz) = (i as f32 * cell - half, j as f32 * cell - half);
                let (dx, dz) = (wx - x, wz - z);
                let a = dx * s + dz * c;
                let b = dx * c - dz * s
                    + wander * (vn2(wx * 5.0, wz * 5.0) + 0.5 * vn2(wx * 14.0, wz * 14.0));
                let d = (a.abs() - hl).max(b.abs() - hw);
                let cov = clamp(0.5 - d / cell, 0.0, 1.0);
                if cov <= 0.0 {
                    continue;
                }
                let k = j * gn + i;
                let bot =
                    ybot.max(self.ground[k] + clear * (0.6 + 0.8 * h2(i as i32 / 2, j as i32 / 2)));
                let cur = self.ground[k] + self.h[k];
                if cur > bot {
                    let dh = (cur - bot) * cov;
                    m += dh * self.rho[k];
                    self.h[k] -= dh;
                    self.loose[k] = self.loose[k].max(0.25);
                    self.touch(i, j);
                }
            }
        }
        m * area
    }
    /// Press a disc down with a load, compacting without removing (tyres, landing chunks, patting).
    pub fn press(&mut self, x: f32, z: f32, r: f32, kpa: f32, amount: f32) -> f32 {
        self.apply_contact(&foreplay_ground::GroundContact {
            flat: amount,
            ..foreplay_ground::GroundContact::paw([x, z], 0.0, r, kpa)
        })
    }

    /// Applies a shared [`foreplay_ground::GroundContact`] event (foot, paw or tyre) to this snow
    /// field, using `contact.flat` as the compaction blend amount in `0..=1`. Returns the deepest
    /// sink (m).
    pub fn apply_contact(&mut self, contact: &foreplay_ground::GroundContact) -> f32 {
        let [x, z] = contact.at;
        let [ax, az] = contact.half;
        if !(ax > 0.0 && az > 0.0 && contact.kpa > 0.0) {
            return 0.0;
        }
        let amount = contact.flat.clamp(0.0, 1.0);
        let Grid { gn, cell, half, .. } = self.g;
        let reach = contact.reach();
        let (i0, i1) = self.g.range(x, reach);
        let (j0, j1) = self.g.range(z, reach);
        let (s, c) = if contact.heading == 0.0 {
            (0.0, 1.0)
        } else {
            (contact.heading.dsin(), contact.heading.dcos())
        };
        let rf = rho_for_pressure(contact.kpa);
        let mut sink: f32 = 0.0;
        for j in j0..=j1 {
            for i in i0..=i1 {
                let (dx, dz) = (i as f32 * cell - half - x, j as f32 * cell - half - z);
                let q = if contact.kind == foreplay_ground::ContactKind::Paw
                    && contact.heading == 0.0
                    && ax == az
                {
                    (dx * dx + dz * dz) / (ax * ax)
                } else {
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
                if q >= 1.0 {
                    continue;
                }
                let k = j * gn + i;
                let target = lerp(self.rho[k], rf.max(self.rho[k]), amount * (1.0 - q * q));
                let h0 = self.h[k];
                let h1 = h0 * self.rho[k] / target;
                self.h[k] = h1;
                self.rho[k] = target;
                self.loose[k] *= 1.0 - 0.5 * amount * (1.0 - q);
                sink = sink.max(h0 - h1);
                self.touch(i, j);
            }
        }
        sink
    }
    /// Drag a round body (a shin, a rolling ball) from a to b with its underside at `ybot`.
    /// The snow in its way goes ahead and to both sides. Returns kg displaced; `spray` of it is
    /// kept back for the caller to throw as chunks and powder.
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
    ) -> (f32, f32) {
        let Grid {
            gn,
            cell,
            half,
            area,
            u: gu,
            ..
        } = self.g;
        let (dx, dz) = (bx - ax, bz - az);
        let l = (dx * dx + dz * dz).sqrt();
        if l < 1e-5 {
            return (0.0, 0.0);
        }
        let (ux, uz) = (dx / l, dz / l);
        let rr = r + cell;
        let (i0, i1) = (
            self.g.range(ax.min(bx), rr).0,
            self.g.range(ax.max(bx), rr).1,
        );
        let (j0, j1) = (
            self.g.range(az.min(bz), rr).0,
            self.g.range(az.max(bz), rr).1,
        );
        let mut m = 0.0;
        for j in j0..=j1 {
            for i in i0..=i1 {
                let (px, pz) = (i as f32 * cell - half - ax, j as f32 * cell - half - az);
                let t = clamp(px * ux + pz * uz, 0.0, l);
                let (ex, ez) = (px - ux * t, pz - uz * t);
                let q = (ex * ex + ez * ez).sqrt()
                    / (r * (1.0 + 0.22 * vn2(i as f32 * gu * 0.2, j as f32 * gu * 0.2)));
                if q >= 1.0 {
                    continue;
                }
                let k = j * gn + i;
                let bot = (ybot + r * 0.5 * q * q * q).max(self.ground[k] + 0.01);
                let cur = self.ground[k] + self.h[k];
                if cur > bot {
                    let dh = cur - bot;
                    m += dh * self.rho[k];
                    self.h[k] -= dh;
                    self.loose[k] = self.loose[k].max(0.45);
                    self.touch(i, j);
                }
            }
        }
        let m = m * area;
        if m <= 0.0 {
            return (0.0, 0.0);
        }
        let keep = m * spray;
        let rest = m - keep;
        let rho = props(self.temp).fresh_rho * 1.5;
        let yaw = uz.datan2(ux);
        let front = rest * ahead;
        self.deposit(
            bx + ux * r * 1.35,
            bz + uz * r * 1.35,
            front,
            r * 0.35,
            r * 0.6,
            yaw,
            rho,
            1.0,
            0.9,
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
                rho,
                0.9,
                0.9,
            );
        }
        (m, keep)
    }

    /// Angle-of-repose relaxation on active tiles. Bonded snow stands nearly vertical; loose snow
    /// slumps to the temperature's repose angle. Returns tiles still moving.
    #[inline(never)]
    pub fn relax(&mut self, max_tiles: usize) -> usize {
        let nt = self.g.nt;
        if self.rough.is_empty() {
            self.rough = (0..128 * 128)
                .map(|q| {
                    1.0 + 0.10
                        * (vn2((q % 128) as f32 * 0.125, (q / 128) as f32 * 0.125) * 0.7
                            + vn2(40.0 + (q % 128) as f32 * 0.31, (q / 128) as f32 * 0.31) * 0.3)
                })
                .collect();
        }
        let rn = std::mem::take(&mut self.rough);
        let (g, tan, passes, c) = (
            self.g,
            props(self.temp).repose_tan.min(0.84),
            self.passes,
            Cells::of(self),
        ); // 40 degrees: what fresh debris piles settle to
        let mut moving = 0;
        if self.parallel {
            // A tile writes one cell past its own border. Tiles of one colour of a 2 x 2 pattern lie a whole
            // tile apart, so each colour can run at once, and the answer does not depend on who runs what.
            let mut list: [Vec<usize>; 4] = Default::default();
            let mut n = 0;
            for step in 0..nt * nt {
                let t = (self.cursor + step) % (nt * nt);
                if self.active[t] != 0 {
                    list[((t / nt) & 1) * 2 + ((t % nt) & 1)].push(t);
                    n += 1;
                    if n >= max_tiles {
                        self.cursor = (t + 1) % (nt * nt);
                        break;
                    }
                }
            }
            for l in &list {
                let tans: Vec<f32> = l.iter().map(|&t| self.tile_tan(t, tan)).collect();
                let l: Vec<(usize, f32)> = l.iter().copied().zip(tans).collect();
                let r = gather(n > 8, &l, |&(t, tan)| {
                    // SAFETY: see above; tiles running together never touch the same cell.
                    unsafe { slump(g, c, t, tan, passes, &rn) }
                });
                for (&(t, _), (big, wake)) in l.iter().zip(r) {
                    moving += self.stirred(t, big, &wake);
                }
            }
        } else {
            let mut done = 0;
            for step in 0..nt * nt {
                if done >= max_tiles {
                    break;
                }
                let t = (self.cursor + step) % (nt * nt);
                if self.active[t] == 0 {
                    continue;
                }
                done += 1;
                let tan = self.tile_tan(t, tan);
                // SAFETY: one tile at a time.
                let (big, wake) = unsafe { slump(g, c, t, tan, passes, &rn) };
                moving += self.stirred(t, big, &wake);
                if done >= max_tiles {
                    self.cursor = (t + 1) % (nt * nt);
                }
            }
        }
        self.rough = rn;
        moving
    }
    /// Book what one tile's slumping did: keep it awake, and wake a neighbour snow really crossed into.
    fn stirred(&mut self, t: usize, big: f32, wake: &[f32; 9]) -> usize {
        let nt = self.g.nt;
        if big <= 1e-5 {
            self.active[t] = 0;
            return 0;
        }
        self.dirty[t] = 1;
        for q in 0..9 {
            if q != 4 && wake[q] > 0.0 {
                let (x, y) = (t % nt + q % 3, t / nt + q / 3);
                if x >= 1 && y >= 1 && x <= nt && y <= nt {
                    let n = (y - 1) * nt + x - 1;
                    self.dirty[n] = 1;
                    self.active[n] = 1;
                }
            }
        }
        1
    }
    /// Render texture `.w` channel: positive liquid fraction, negative refrozen crust fraction.
    #[inline(always)]
    pub(crate) fn wet_channel(&self, k: usize) -> f32 {
        if !self.liq.is_empty() && self.liq[k] > 0.0 {
            self.liq[k]
        } else if !self.ice.is_empty() {
            -self.ice[k]
        } else {
            0.0
        }
    }
    /// Uniform snowfall in kg/m2 on a few random tiles per call, so the trails slowly soften.
    pub fn snowfall(&mut self, kg_m2: f32, rng: &mut Rng, tiles: usize) {
        let Grid { gn, nt, .. } = self.g;
        let rho = props(self.temp).fresh_rho * 0.8;
        let f = kg_m2 * (nt * nt) as f32 / tiles as f32;
        for _ in 0..tiles {
            let t = rng.u() as usize % (nt * nt);
            let (ti, tj) = (t % nt, t / nt);
            for j in tj * TILE..(tj + 1) * TILE {
                for i in ti * TILE..(ti + 1) * TILE {
                    let k = j * gn + i;
                    let dh = f / rho * (0.5 + h2(i as i32, j as i32));
                    let h = self.h[k];
                    self.rho[k] = (h * self.rho[k] + dh * rho) / (h + dh);
                    self.h[k] = h + dh;
                    self.loose[k] *= 0.98;
                }
            }
            self.dirty[t] = 1;
        }
    }
    /// 5-tap upwind horizon shelter factor (Winstral-style slope along `(-ux, -uz)` upwind ray).
    fn lee_shelter(&self, i: usize, j: usize, ux: f32, uz: f32, wind_k: f32) -> f32 {
        const TAPS: [f32; 5] = [0.06, 0.12, 0.24, 0.48, 0.80];
        let Grid { gn, cell, .. } = self.g;
        let y0 = self.ground[j * gn + i] + self.h[j * gn + i];
        let (mut sum_s, mut max_s) = (0.0f32, -1.0f32);
        for (ti, &base_d) in TAPS.iter().enumerate() {
            let d = base_d.max(cell * (ti + 1) as f32);
            let si = (i as f32 + ux * d / cell)
                .round()
                .clamp(0.0, (gn - 1) as f32) as usize;
            let sj = (j as f32 + uz * d / cell)
                .round()
                .clamp(0.0, (gn - 1) as f32) as usize;
            let sk = sj * gn + si;
            let s = clamp((self.ground[sk] + self.h[sk] - y0) / d, -1.0, 2.0);
            sum_s += s;
            max_s = max_s.max(s);
        }
        let occ = 0.5 * (sum_s * 0.2) + 0.5 * max_s;
        clamp(1.0 + 3.0 * wind_k * occ, 0.25, 4.0)
    }
    /// Mass-conserving snowfall in kg/m2 (field average) with 5-tap upwind lee-shelter weighting.
    /// `wind` is horizontal velocity `[wx, wz]` in m/s blowing toward `(wx, wz)`. When `tiles >= nt * nt`,
    /// every tile is swept once; otherwise `tiles` random tiles are chosen. Zero wind keeps the
    /// uniform noise pattern of [`Self::snowfall`] while strictly conserving mass. Returns exact kg added.
    pub fn snowfall_wind(
        &mut self,
        kg_m2: f32,
        rng: &mut Rng,
        tiles: usize,
        wind: [f32; 2],
    ) -> f64 {
        if !kg_m2.is_finite() || kg_m2 <= 0.0 || tiles == 0 {
            return 0.0;
        }
        let Grid { gn, nt, area, .. } = self.g;
        let n_tiles = nt * nt;
        if n_tiles == 0 {
            return 0.0;
        }
        let picked: Vec<usize> = if tiles >= n_tiles {
            (0..n_tiles).collect()
        } else {
            (0..tiles).map(|_| rng.u() as usize % n_tiles).collect()
        };
        let speed2 = wind[0] * wind[0] + wind[1] * wind[1];
        let (use_wind, ux, uz, wind_k) = if speed2.is_finite() && speed2 > 1e-8 {
            let speed = speed2.sqrt();
            (
                true,
                -wind[0] / speed,
                -wind[1] / speed,
                clamp(speed / 4.0, 0.0, 1.0),
            )
        } else {
            (false, 0.0, 0.0, 0.0)
        };
        let mut weights = vec![0.0f32; picked.len() * TILE * TILE];
        let mut w_sum = 0.0f64;
        for (p_idx, &t) in picked.iter().enumerate() {
            let (ti, tj) = (t % nt, t / nt);
            let base = p_idx * TILE * TILE;
            for j in tj * TILE..(tj + 1) * TILE {
                for i in ti * TILE..(ti + 1) * TILE {
                    let shelter = if use_wind {
                        self.lee_shelter(i, j, ux, uz, wind_k)
                    } else {
                        1.0
                    };
                    let w = (0.5 + h2(i as i32, j as i32)) * shelter;
                    weights[base + (j - tj * TILE) * TILE + (i - ti * TILE)] = w;
                    w_sum += w as f64;
                }
            }
        }
        if w_sum <= 0.0 {
            return 0.0;
        }
        let rho = (props(self.temp).fresh_rho * 0.8) as f64;
        let total_kg_m2 = kg_m2 as f64 * (gn * gn) as f64;
        let area64 = area as f64;
        let mut added = 0.0f64;
        for (p_idx, &t) in picked.iter().enumerate() {
            let (ti, tj) = (t % nt, t / nt);
            let base = p_idx * TILE * TILE;
            for j in tj * TILE..(tj + 1) * TILE {
                for i in ti * TILE..(ti + 1) * TILE {
                    let k = j * gn + i;
                    let w = weights[base + (j - tj * TILE) * TILE + (i - ti * TILE)] as f64;
                    let dm_m2 = total_kg_m2 * (w / w_sum);
                    let dh = dm_m2 / rho;
                    let h0 = self.h[k] as f64;
                    let m0 = h0 * self.rho[k] as f64;
                    let nh = h0 + dh;
                    if nh > 0.0 {
                        let r1 = ((m0 + dm_m2) / nh) as f32;
                        let h1 = nh as f32;
                        added += (h1 as f64 * r1 as f64 - m0) * area64;
                        self.rho[k] = r1;
                        self.h[k] = h1;
                        self.loose[k] *= 0.98;
                    }
                }
            }
            self.dirty[t] = 1;
        }
        added
    }
}

/// Signed IEEE-754 binary16 encoding; NaN and magnitudes below the smallest normal half become zero,
/// and finite rounding saturates at ±65504.0 (`0x7bff` / `0xfbff`).
pub(crate) fn half(x: f32) -> u16 {
    if x.is_nan() {
        return 0;
    }
    let sign = ((x.to_bits() >> 16) & 0x8000) as u16;
    let b = x.abs().to_bits();
    let e = (b >> 23) as i32 - 112;
    if e <= 0 {
        0
    } else {
        let mag = (((e as u32) << 10) | ((b >> 13) & 0x3ff)).min(0x7bff) + ((b >> 12) & 1);
        sign | mag.min(0x7bff) as u16
    }
}

/// Half-open texel rectangle `[x0, x1) × [y0, y1)` inside a square heightfield of side `gn`.
#[cfg(any(feature = "render", test))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DirtyRect {
    pub x0: u32,
    pub y0: u32,
    pub x1: u32,
    pub y1: u32,
}
#[cfg(any(feature = "render", test))]
impl DirtyRect {
    pub(crate) fn width(self) -> u32 {
        self.x1.saturating_sub(self.x0)
    }
    pub(crate) fn height(self) -> u32 {
        self.y1.saturating_sub(self.y0)
    }
    fn touches(self, other: Self) -> bool {
        self.x0 <= other.x1 && other.x0 <= self.x1 && self.y0 <= other.y1 && other.y0 <= self.y1
    }
    fn union(self, other: Self) -> Self {
        DirtyRect {
            x0: self.x0.min(other.x0),
            y0: self.y0.min(other.y0),
            x1: self.x1.max(other.x1),
            y1: self.y1.max(other.y1),
        }
    }
}

#[cfg(any(feature = "render", test))]
pub(crate) const MAX_LG_RECTS: usize = 16;

/// Expand modified heightfield runs `[x, y, w, h]` to cover every texel whose directional
/// shadow (up to `reach` m along `sun`) or ambient cavity (radius `0.25` m) can change.
#[cfg(any(feature = "render", test))]
pub(crate) fn expand_light_rects(
    runs: &[[u32; 4]],
    gn: usize,
    cell: f32,
    sun: [f32; 3],
    reach: f32,
) -> Vec<DirtyRect> {
    if runs.is_empty() || gn == 0 || !cell.is_finite() || cell <= 0.0 {
        return vec![];
    }
    let reach = if reach.is_finite() {
        reach.max(0.0)
    } else {
        0.0
    };
    let max_g = gn as isize;
    let ao_pad = (0.25 / cell).ceil() as isize + 1;
    let sx = -sun[0] * reach / cell;
    let sz = -sun[2] * reach / cell;
    let px0 = ((sx.floor() as isize).min(0) - 1).min(-ao_pad);
    let px1 = ((sx.ceil() as isize).max(0) + 1).max(ao_pad);
    let pz0 = ((sz.floor() as isize).min(0) - 1).min(-ao_pad);
    let pz1 = ((sz.ceil() as isize).max(0) + 1).max(ao_pad);

    let mut rects: Vec<DirtyRect> = Vec::with_capacity(runs.len());
    for &[x, y, w, h] in runs {
        if w == 0 || h == 0 {
            continue;
        }
        let x0 = (x as isize + px0).clamp(0, max_g) as u32;
        let y0 = (y as isize + pz0).clamp(0, max_g) as u32;
        let x1 = ((x + w) as isize + px1).clamp(0, max_g) as u32;
        let y1 = ((y + h) as isize + pz1).clamp(0, max_g) as u32;
        if x0 < x1 && y0 < y1 {
            rects.push(DirtyRect { x0, y0, x1, y1 });
        }
    }
    let mut i = 0;
    while i < rects.len() {
        let mut merged = false;
        let mut j = i + 1;
        while j < rects.len() {
            if rects[i].touches(rects[j]) {
                rects[i] = rects[i].union(rects[j]);
                rects.swap_remove(j);
                merged = true;
            } else {
                j += 1;
            }
        }
        if !merged {
            i += 1;
        }
    }
    if rects.len() > MAX_LG_RECTS {
        let mut bound = rects[0];
        for &r in &rects[1..] {
            bound = bound.union(r);
        }
        vec![bound]
    } else {
        rects
    }
}

/// Marks the cells of a row that are steep enough against a neighbour to slide, or that stand alone. False: none.
#[inline(always)]
fn stir<const W: usize>(sf: &[f32], q: usize, steep: f32, lone: f32, hot: &mut [u32]) -> bool {
    let n = hot.len();
    let row = |a: usize| &sf[a..a + n];
    let (s, l, r, u) = (row(q), row(q - 1), row(q + 1), row(q - W));
    let (d, dr, dl) = (row(q + W), row(q + W + 1), row(q + W - 1));
    let diag = steep * 1.414;
    let mut any = 0u32;
    for i in 0..n {
        let c = s[i];
        let a = ((c - r[i]).abs() >= steep) as u32
            | ((c - d[i]).abs() >= steep) as u32
            | ((c - dr[i]).abs() >= diag) as u32
            | ((c - dl[i]).abs() >= diag) as u32;
        let b = (c - l[i] > lone) as u32
            & (c - r[i] > lone) as u32
            & (c - u[i] > lone) as u32
            & (c - d[i] > lone) as u32;
        hot[i] = a | b;
        any |= a | b;
    }
    any != 0
}

/// Slump one tile against its neighbours. Returns the largest move and how much crossed each border.
///
/// # Safety
/// Writes cells of tile `t` and one cell around it: nobody else may touch those meanwhile.
#[inline(never)]
unsafe fn slump(
    g: Grid,
    f: Cells,
    t: usize,
    loose_tan: f32,
    passes: usize,
    rn: &[f32],
) -> (f32, [f32; 9]) {
    let Grid { gn, cell, nt, .. } = g;
    let bond = 5.5f32;
    let min_tan = loose_tan * 0.98;
    // SAFETY: the caller keeps others away; every index is inside the field because the outer ring of cells is left out.
    unsafe {
        let (ti, tj) = (t % nt, t / nt);
        let mut big = 0.0f32;
        let mut wake = [0.0f32; 9]; // how much crossed each border
        let (i0, j0) = ((ti * TILE).max(1), (tj * TILE).max(1));
        let (i1, j1) = (((ti + 1) * TILE).min(gn - 2), ((tj + 1) * TILE).min(gn - 2));
        // work on a local copy of the surface: most cells are rejected by four compares
        const W: usize = TILE + 2;
        let mut sf = [0.0f32; W * W];
        let (oi, oj) = (i0 - 1, j0 - 1);
        for j in 0..(j1 - oj + 1).min(W) {
            let k = (oj + j) * gn + oi;
            for i in 0..(i1 - oi + 1).min(W) {
                sf[j * W + i] = *f.ground.add(k + i) + *f.h.add(k + i);
            }
        }
        for pass in 0..passes {
            let mut pb = 0.0f32;
            for j in j0..j1 {
                // most cells are at rest: a vector pass over the row marks those that could move
                let mut hot = [0u32; TILE];
                if !stir::<W>(
                    &sf,
                    (j - oj) * W + 1,
                    cell * min_tan,
                    cell * 0.22,
                    &mut hot[..i1 - i0],
                ) {
                    continue;
                }
                let mut near = 0; // cells just after one that moved are looked at too
                for i in i0..i1 {
                    if hot[i - i0] == 0 && near == 0 {
                        continue;
                    }
                    near = if near > 0 { near - 1 } else { 0 };
                    let k = j * gn + i;
                    let q = (j - oj) * W + i - oi;
                    // four axes, so piles come out round instead of as pyramids
                    for (nk, nq, ds) in [
                        (k + 1, q + 1, 1.0f32),
                        (k + gn, q + W, 1.0),
                        (k + gn + 1, q + W + 1, 1.414),
                        (k + gn - 1, q + W - 1, 1.414),
                    ] {
                        let d = sf[q] - sf[nq];
                        if d.abs() < cell * ds * min_tan {
                            continue;
                        }
                        let (hi, lo, hq, lq, d) = if d > 0.0 {
                            (k, nk, q, nq, d)
                        } else {
                            (nk, k, nq, q, -d)
                        };
                        let l = *f.loose.add(hi);
                        let flat = cell * ds * lerp(bond, loose_tan, smooth(0.1, 0.7, l));
                        if d < flat * 0.98 {
                            continue;
                        }
                        let lim = flat * rn[((hi / gn) & 127) * 128 + (hi & 127)];
                        if d > lim * 1.10 && *f.h.add(hi) > 1e-4 {
                            // aim a little below the limit: slopes stop instead of creeping for minutes
                            let mv = ((d - lim * 0.90) * if ds > 1.0 { 0.30 } else { 0.45 })
                                .min(*f.h.add(hi));
                            let r = *f.rho.add(hi);
                            let h0 = *f.h.add(lo);
                            *f.h.add(hi) -= mv;
                            f.add_cell(lo, hi, mv, r, (l + 0.25).min(1.0));
                            *f.loose.add(lo) = (*f.loose.add(lo)).max(l * 0.8);
                            sf[hq] -= mv;
                            sf[lq] += *f.h.add(lo) - h0;
                            pb = pb.max(mv);
                            near = 2;
                            let (a, b) = ((nk % gn) / TILE + 1 - ti, (nk / gn) / TILE + 1 - tj);
                            wake[b * 3 + a] = wake[b * 3 + a].max(mv);
                        }
                    }
                    // a lone loose cell standing over all its neighbours topples at once
                    let (s, a, b, c, e) = (sf[q], sf[q - 1], sf[q + 1], sf[q - W], sf[q + W]);
                    if s - a.max(b).max(c).max(e) > cell * 0.22 && *f.loose.add(k) > 0.4 {
                        let mv = ((s - (a + b + c + e) * 0.25) * 0.16).min(*f.h.add(k) * 0.25);
                        if mv > 1e-5 {
                            let (r, l) = (*f.rho.add(k), *f.loose.add(k));
                            *f.h.add(k) -= mv * 4.0;
                            sf[q] -= mv * 4.0;
                            for (n, m) in [
                                (k - 1, q - 1),
                                (k + 1, q + 1),
                                (k - gn, q - W),
                                (k + gn, q + W),
                            ] {
                                let h0 = *f.h.add(n);
                                f.add_cell(n, k, mv, r, l);
                                sf[m] += *f.h.add(n) - h0;
                            }
                            pb = pb.max(mv);
                        }
                    }
                }
            }
            big = big.max(pb);
            if pb < 4e-3 || pass + 1 == passes {
                break;
            }
        }

        (big, wake)
    }
}

/// Raw view of the field's columns, so that tiles that do not overlap can be worked on at once.
#[derive(Clone, Copy)]
pub(crate) struct Cells {
    pub ground: *mut f32,
    pub h: *mut f32,
    pub rho: *mut f32,
    pub loose: *mut f32,
    /// these three are null while nothing has melted
    pub liq: *mut f32,
    pub ice: *mut f32,
    pub runoff: *mut f32,
}
// SAFETY: a set of addresses. Every use says why no two workers reach the same cell.
unsafe impl Send for Cells {}
// SAFETY: as above.
unsafe impl Sync for Cells {}
impl Cells {
    pub fn of(f: &mut Field) -> Cells {
        let wet = |a: &mut Vec<f32>| {
            if a.is_empty() {
                std::ptr::null_mut()
            } else {
                a.as_mut_ptr()
            }
        };
        Cells {
            ground: f.ground.as_mut_ptr(),
            h: f.h.as_mut_ptr(),
            rho: f.rho.as_mut_ptr(),
            loose: f.loose.as_mut_ptr(),
            liq: wet(&mut f.liq),
            ice: wet(&mut f.ice),
            runoff: wet(&mut f.runoff),
        }
    }
    #[inline(always)]
    unsafe fn add_cell(&self, k: usize, from: usize, dh: f32, rho: f32, loose: f32) {
        // SAFETY: the caller owns cells `k` and `from`.
        unsafe {
            let h = *self.h.add(k);
            let nh = h + dh;
            if nh > 1e-6 {
                if !self.liq.is_null() {
                    // the water goes along
                    let (a, b) = (h * *self.rho.add(k), dh * rho);
                    *self.liq.add(k) = (a * *self.liq.add(k) + b * *self.liq.add(from)) / (a + b);
                }
                *self.rho.add(k) = (h * *self.rho.add(k) + dh * rho) / nh;
                let w = clamp(dh / 0.004, 0.0, 1.0);
                *self.loose.add(k) = (*self.loose.add(k)).max(loose * w).min(1.0);
                *self.h.add(k) = nh;
            }
        }
    }
}
