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
    active_words: Vec<u64>,
    active_count: usize,
    relax_lists: [Vec<usize>; 4],
    relax_pairs: Vec<(usize, f32)>,
    wind_picked: Vec<usize>,
    wind_weights: Vec<f32>,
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
    let t = if t.is_finite() {
        t
    } else if t.is_infinite() {
        if t.is_sign_positive() { 100.0 } else { -100.0 }
    } else {
        -3.0
    };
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
    if !kpa.is_finite() {
        return if kpa.is_infinite() && kpa.is_sign_positive() {
            620.0
        } else {
            rho_for_pressure(0.5)
        };
    }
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
            active_words: vec![0; (nt * nt).div_ceil(64)],
            active_count: 0,
            relax_lists: Default::default(),
            relax_pairs: Vec::new(),
            wind_picked: Vec::new(),
            wind_weights: Vec::new(),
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
        // Outside this box `walkway(x, z)` is strictly >= 0.1 (skip per-cell walkway calls).
        let (x_min, x_max) = (at(ti), at(ti + TILE - 1));
        let (z_min, z_max) = (at(tj), at(tj + TILE - 1));
        let near_walk = x_max > -7.82 && x_min < -2.18 && z_max > -11.1 && z_min < 1.1;
        let may_crust = (x_max * 0.66 - z_min * 0.75 - 8.6) > -3.4
            && (x_min * 0.66 - z_max * 0.75 - 8.6) < 3.4
            && (x_max + z_max * 0.4 + 2.0) > -9.0;
        let mut lat = [[0.0f32; L * L]; 2];
        for b in 0..L {
            for a in 0..L {
                let (x, z) = (at((ti + a * 4).min(gn - 4)), at((tj + b * 4).min(gn - 4)));
                lat[0][b * L + a] = ground_at(x, z);
                lat[1][b * L + a] = depth_at(x, z);
            }
        }
        for j in 0..TILE {
            let z = at(tj + j);
            let qj = (j / 4) * L;
            let v = (j & 3) as f32 * 0.25;
            let j_exact = j & 3 == 0;
            for i in 0..TILE {
                let x = at(ti + i);
                let k = j * TILE + i;
                if (i & 3 == 0 && j_exact) || (near_walk && walkway(x, z) < 0.1) {
                    o[0][k] = ground_at(x, z);
                    o[1][k] = depth_at(x, z);
                } else {
                    let u = (i & 3) as f32 * 0.25;
                    let q = qj + i / 4;
                    let a0 = &lat[0];
                    o[0][k] = lerp(lerp(a0[q], a0[q + 1], u), lerp(a0[q + L], a0[q + L + 1], u), v);
                    let a1 = &lat[1];
                    o[1][k] = lerp(lerp(a1[q], a1[q + 1], u), lerp(a1[q + L], a1[q + L + 1], u), v);
                }
                o[2][k] = if may_crust { crust_at(x, z) * 0.6 } else { 0.0 };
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
        self.active.fill(0);
        self.active_words.fill(0);
        self.active_count = 0;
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
    pub(crate) fn set_active(&mut self, t: usize, on: bool) {
        let w = t >> 6;
        let bit = 1u64 << (t & 63);
        if on {
            if self.active[t] == 0 {
                self.active[t] = 1;
                self.active_words[w] |= bit;
                self.active_count += 1;
            }
        } else if self.active[t] != 0 {
            self.active[t] = 0;
            self.active_words[w] &= !bit;
            self.active_count -= 1;
        }
    }
    #[cfg(test)]
    pub(crate) fn active_count(&self) -> usize {
        self.active_count
    }
    #[inline(always)]
    pub fn touch(&mut self, i: usize, j: usize) {
        let t = (j / TILE) * self.g.nt + i / TILE;
        self.dirty[t] = 1;
        self.set_active(t, true);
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
        if !(dh.is_finite() && dh > 0.0 && rho.is_finite() && rho >= 0.0 && loose.is_finite()) {
            return;
        }
        let h = self.h[k];
        let nh = h + dh;
        if nh.is_finite() && nh > 1e-6 {
            let nr = (h * self.rho[k] + dh * rho) / nh;
            if nr.is_finite() {
                self.rho[k] = nr;
                let w = clamp(dh / 0.004, 0.0, 1.0);
                self.loose[k] = self.loose[k].max(loose * w).min(1.0);
                self.h[k] = nh;
            }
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
        if !mass.is_finite() || mass <= 0.0 {
            return true;
        }
        if !(x.is_finite()
            && z.is_finite()
            && sx.is_finite()
            && sz.is_finite()
            && yaw.is_finite()
            && rho.is_finite()
            && rho > 0.0
            && loose.is_finite()
            && lump.is_finite())
        {
            return false;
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
        let mut out = StampOut::default();
        if !(x.is_finite()
            && z.is_finite()
            && yaw.is_finite()
            && len.is_finite()
            && len > 0.0
            && wid.is_finite()
            && wid > 0.0
            && kpa.is_finite()
            && kpa >= 0.0)
        {
            return out;
        }
        let p = self.props_at(x, z);
        let depth = self.depth(x, z);
        let g = self.ground_h(x, z);
        let rho0 = self.density(x, z).max(30.0);
        let crust = crust_at(x, z) * (1.0 - self.looseness(x, z)) * smooth(-0.5, -4.0, self.temp);
        // a night's frost on wet snow carries as well as wind crust does
        let frost = self.glaze(x, z) * (1.0 - self.looseness(x, z)) * smooth(0.5, -1.0, self.temp);
        let crust = crust.max(frost);
        out.depth = depth;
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
        if !(x.is_finite()
            && y.is_finite()
            && z.is_finite()
            && rx.is_finite()
            && rx > 0.0
            && ry.is_finite()
            && ry > 0.0
            && rz.is_finite()
            && rz > 0.0
            && yaw.is_finite()
            && rough.is_finite())
        {
            return 0.0;
        }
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
        if !(x.is_finite()
            && z.is_finite()
            && yaw.is_finite()
            && hw.is_finite()
            && hw > 0.0
            && hl.is_finite()
            && hl > 0.0
            && ybot.is_finite()
            && clear.is_finite()
            && wander.is_finite())
        {
            return 0.0;
        }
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
        if !(x.is_finite()
            && z.is_finite()
            && ax.is_finite()
            && ax > 0.0
            && az.is_finite()
            && az > 0.0
            && contact.kpa.is_finite()
            && contact.kpa > 0.0
            && contact.heading.is_finite()
            && contact.flat.is_finite())
        {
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
                if !(target.is_finite() && target > 0.0) {
                    continue;
                }
                let h0 = self.h[k];
                let h1 = h0 * self.rho[k] / target;
                if !h1.is_finite() {
                    continue;
                }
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
        if !(ax.is_finite()
            && az.is_finite()
            && bx.is_finite()
            && bz.is_finite()
            && r.is_finite()
            && r > 0.0
            && ybot.is_finite()
            && ahead.is_finite()
            && spray.is_finite())
        {
            return (0.0, 0.0);
        }
        let (dx, dz) = (bx - ax, bz - az);
        let l = (dx * dx + dz * dz).sqrt();
        if !(l >= 1e-5 && l.is_finite()) {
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
        if self.active_count == 0 || max_tiles == 0 {
            return 0;
        }
        let nt = self.g.nt;
        let n_tiles = nt * nt;
        if n_tiles == 0 {
            return 0;
        }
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
        let (g, tan, passes) = (
            self.g,
            props(self.temp).repose_tan.min(0.84),
            self.passes,
        ); // 40 degrees: what fresh debris piles settle to
        let wet = !self.liq.is_empty();
        let mut moving = 0;
        let start = self.cursor % n_tiles;
        let n_words = self.active_words.len();
        let start_w = start >> 6;
        let start_b = start & 63;
        if self.parallel {
            // A tile writes one cell past its own border. Tiles of one colour of a 2 x 2 pattern lie a whole
            // tile apart, so each colour can run at once, and the answer does not depend on who runs what.
            let mut lists = std::mem::take(&mut self.relax_lists);
            for l in &mut lists {
                l.clear();
            }
            let mut pairs = std::mem::take(&mut self.relax_pairs);
            let mut n = 0usize;
            let mut new_cursor = self.cursor;
            'scan_par: for slot in 0..=n_words {
                let (w, mut mask) = if slot == 0 {
                    (start_w, self.active_words[start_w] & (!0u64 << start_b))
                } else if slot == n_words {
                    if start_b == 0 {
                        break;
                    }
                    (start_w, self.active_words[start_w] & ((1u64 << start_b) - 1))
                } else {
                    let w = (start_w + slot) % n_words;
                    (w, self.active_words[w])
                };
                while mask != 0 {
                    let b = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let t = (w << 6) + b;
                    if t >= n_tiles {
                        break;
                    }
                    lists[((t / nt) & 1) * 2 + ((t % nt) & 1)].push(t);
                    n += 1;
                    if n >= max_tiles {
                        new_cursor = (t + 1) % n_tiles;
                        break 'scan_par;
                    }
                }
            }
            self.cursor = new_cursor;
            let c = Cells::of(self);
            let par_run = n > 8;
            for l in &lists {
                if l.is_empty() {
                    continue;
                }
                pairs.clear();
                for &t in l {
                    pairs.push((t, self.tile_tan(t, tan)));
                }
                if par_run {
                    let r = gather(true, &pairs, |&(t, tan)| {
                        // SAFETY: see above; tiles running together never touch the same cell.
                        unsafe {
                            if wet {
                                slump::<true>(g, c, t, tan, passes, &rn)
                            } else {
                                slump::<false>(g, c, t, tan, passes, &rn)
                            }
                        }
                    });
                    for (&(t, _), (big, wake)) in pairs.iter().zip(r) {
                        moving += self.stirred(t, big, &wake);
                    }
                } else {
                    for &(t, ttan) in &pairs {
                        // SAFETY: one tile at a time.
                        let (big, wake) = unsafe {
                            if wet {
                                slump::<true>(g, c, t, ttan, passes, &rn)
                            } else {
                                slump::<false>(g, c, t, ttan, passes, &rn)
                            }
                        };
                        moving += self.stirred(t, big, &wake);
                    }
                }
            }
            self.relax_lists = lists;
            self.relax_pairs = pairs;
        } else {
            let mut list = std::mem::take(&mut self.relax_lists[0]);
            list.clear();
            let mut new_cursor = self.cursor;
            'scan_seq: for slot in 0..=n_words {
                let (w, mut mask) = if slot == 0 {
                    (start_w, self.active_words[start_w] & (!0u64 << start_b))
                } else if slot == n_words {
                    if start_b == 0 {
                        break;
                    }
                    (start_w, self.active_words[start_w] & ((1u64 << start_b) - 1))
                } else {
                    let w = (start_w + slot) % n_words;
                    (w, self.active_words[w])
                };
                while mask != 0 {
                    let b = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let t = (w << 6) + b;
                    if t >= n_tiles {
                        break;
                    }
                    list.push(t);
                    if list.len() >= max_tiles {
                        new_cursor = (t + 1) % n_tiles;
                        break 'scan_seq;
                    }
                }
            }
            self.cursor = new_cursor;
            let c = Cells::of(self);
            for &t in &list {
                let ttan = self.tile_tan(t, tan);
                // SAFETY: one tile at a time.
                let (big, wake) = unsafe {
                    if wet {
                        slump::<true>(g, c, t, ttan, passes, &rn)
                    } else {
                        slump::<false>(g, c, t, ttan, passes, &rn)
                    }
                };
                moving += self.stirred(t, big, &wake);
            }
            self.relax_lists[0] = list;
        }
        self.rough = rn;
        moving
    }
    /// Book what one tile's slumping did: keep it awake, and wake a neighbour snow really crossed into.
    fn stirred(&mut self, t: usize, big: f32, wake: &[f32; 9]) -> usize {
        let nt = self.g.nt;
        if !(big > 1e-5) {
            self.set_active(t, false);
            return 0;
        }
        self.dirty[t] = 1;
        for q in 0..9 {
            if q != 4 && wake[q] > 0.0 {
                let (x, y) = (t % nt + q % 3, t / nt + q / 3);
                if x >= 1 && y >= 1 && x <= nt && y <= nt {
                    let n = (y - 1) * nt + x - 1;
                    self.dirty[n] = 1;
                    self.set_active(n, true);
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
        if !kg_m2.is_finite() || kg_m2 <= 0.0 || tiles == 0 || nt == 0 {
            return;
        }
        let rho = props(self.temp).fresh_rho * 0.8;
        let f = kg_m2 * (nt * nt) as f32 / tiles as f32;
        if !f.is_finite() || rho <= 0.0 {
            return;
        }
        for _ in 0..tiles {
            let t = rng.u() as usize % (nt * nt);
            let (ti, tj) = (t % nt, t / nt);
            for j in tj * TILE..(tj + 1) * TILE {
                for i in ti * TILE..(ti + 1) * TILE {
                    let k = j * gn + i;
                    let dh = f / rho * (0.5 + h2(i as i32, j as i32));
                    let h = self.h[k];
                    let nh = h + dh;
                    if nh > 0.0 && nh.is_finite() {
                        self.rho[k] = (h * self.rho[k] + dh * rho) / nh;
                        self.h[k] = nh;
                    }
                    self.loose[k] *= 0.98;
                }
            }
            self.dirty[t] = 1;
        }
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
        const TAPS: [f32; 5] = [0.06, 0.12, 0.24, 0.48, 0.80];
        if !kg_m2.is_finite() || kg_m2 <= 0.0 || tiles == 0 {
            return 0.0;
        }
        let Grid { gn, nt, area, cell, .. } = self.g;
        let n_tiles = nt * nt;
        if n_tiles == 0 || gn == 0 || !(cell > 0.0 && cell.is_finite()) {
            return 0.0;
        }
        let mut picked = std::mem::take(&mut self.wind_picked);
        picked.clear();
        if tiles >= n_tiles {
            picked.extend(0..n_tiles);
        } else {
            picked.reserve(tiles);
            for _ in 0..tiles {
                picked.push(rng.u() as usize % n_tiles);
            }
        }
        let speed2 = wind[0] * wind[0] + wind[1] * wind[1];
        let (use_wind, ux, uz, wk3) = if speed2.is_finite() && speed2 > 1e-8 {
            let speed = speed2.sqrt();
            (
                true,
                -wind[0] / speed,
                -wind[1] / speed,
                3.0 * clamp(speed / 4.0, 0.0, 1.0),
            )
        } else {
            (false, 0.0, 0.0, 0.0)
        };
        let rho = (props(self.temp).fresh_rho * 0.8) as f64;
        let total_kg_m2 = kg_m2 as f64 * (gn * gn) as f64;
        let area64 = area as f64;
        let mut added = 0.0f64;

        if !use_wind {
            // Deterministic h2 noise: skip allocating/storing a weights buffer entirely.
            let mut w_sum = 0.0f64;
            for &t in &picked {
                let (ti, tj) = ((t % nt) * TILE, (t / nt) * TILE);
                for j in tj..tj + TILE {
                    for i in ti..ti + TILE {
                        w_sum += (0.5 + h2(i as i32, j as i32)) as f64;
                    }
                }
            }
            if w_sum > 0.0 && w_sum.is_finite() {
                let scale = total_kg_m2 / w_sum;
                let inv_rho = 1.0 / rho;
                for &t in &picked {
                    let (ti, tj) = ((t % nt) * TILE, (t / nt) * TILE);
                    for j in tj..tj + TILE {
                        let row = j * gn;
                        for i in ti..ti + TILE {
                            let k = row + i;
                            let w = (0.5 + h2(i as i32, j as i32)) as f64;
                            let dm_m2 = scale * w;
                            let dh = dm_m2 * inv_rho;
                            let h0 = self.h[k] as f64;
                            let m0 = h0 * self.rho[k] as f64;
                            let nh = h0 + dh;
                            if nh > 0.0 && nh.is_finite() {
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
            }
            self.wind_picked = picked;
            return added;
        }

        // Precompute the 5 upwind tap steps once per call.
        let gn_max = (gn - 1) as f32;
        let mut tap_d = [0.0f32; 5];
        let mut tap_dx = [0.0f32; 5];
        let mut tap_dz = [0.0f32; 5];
        for (ti, &base_d) in TAPS.iter().enumerate() {
            let d = base_d.max(cell * (ti + 1) as f32);
            tap_d[ti] = d;
            tap_dx[ti] = ux * d / cell;
            tap_dz[ti] = uz * d / cell;
        }

        let mut weights = std::mem::take(&mut self.wind_weights);
        let need = picked.len() * TILE * TILE;
        weights.clear();
        weights.resize(need, 0.0);
        let mut w_sum = 0.0f64;
        #[cfg(feature = "parallel")]
        let par_weights = self.parallel && picked.len() > 8;
        #[cfg(not(feature = "parallel"))]
        let par_weights = false;
        if par_weights {
            let mut tile_sums = vec![0.0f64; picked.len()];
            let ground = &self.ground;
            let h_slice = &self.h;
            #[cfg(feature = "parallel")]
            {
                use rayon::prelude::*;
                let chunks: Vec<(&usize, &mut [f32], &mut f64)> = picked
                    .iter()
                    .zip(weights.chunks_exact_mut(TILE * TILE))
                    .zip(tile_sums.iter_mut())
                    .map(|((t, w), s)| (t, w, s))
                    .collect();
                chunks.into_par_iter().for_each(|(&t, tile_w, slot)| {
                    let (ti, tj) = ((t % nt) * TILE, (t / nt) * TILE);
                    let mut sum = 0.0f64;
                    for lj in 0..TILE {
                        let j = tj + lj;
                        let row = j * gn;
                        let jf = j as f32;
                        let tap_row = [
                            ((jf + tap_dz[0]).round().clamp(0.0, gn_max) as usize) * gn,
                            ((jf + tap_dz[1]).round().clamp(0.0, gn_max) as usize) * gn,
                            ((jf + tap_dz[2]).round().clamp(0.0, gn_max) as usize) * gn,
                            ((jf + tap_dz[3]).round().clamp(0.0, gn_max) as usize) * gn,
                            ((jf + tap_dz[4]).round().clamp(0.0, gn_max) as usize) * gn,
                        ];
                        let w_row = &mut tile_w[lj * TILE..(lj + 1) * TILE];
                        for li in 0..TILE {
                            let i = ti + li;
                            let iflt = i as f32;
                            let y0 = ground[row + i] + h_slice[row + i];
                            let (mut sum_s, mut max_s) = (0.0f32, -1.0f32);
                            for tp in 0..5 {
                                let si = (iflt + tap_dx[tp]).round().clamp(0.0, gn_max) as usize;
                                let sk = tap_row[tp] + si;
                                let s = clamp((ground[sk] + h_slice[sk] - y0) / tap_d[tp], -1.0, 2.0);
                                sum_s += s;
                                max_s = max_s.max(s);
                            }
                            let occ = 0.5 * (sum_s * 0.2) + 0.5 * max_s;
                            let shelter = clamp(1.0 + wk3 * occ, 0.25, 4.0);
                            let w = (0.5 + h2(i as i32, j as i32)) * shelter;
                            w_row[li] = w;
                            sum += w as f64;
                        }
                    }
                    *slot = sum;
                });
            }
            for s in tile_sums {
                w_sum += s;
            }
        } else {
            for (p_idx, &t) in picked.iter().enumerate() {
                let (ti, tj) = ((t % nt) * TILE, (t / nt) * TILE);
                let tile_w = &mut weights[p_idx * TILE * TILE..(p_idx + 1) * TILE * TILE];
                let mut sum = 0.0f64;
                for lj in 0..TILE {
                    let j = tj + lj;
                    let row = j * gn;
                    let jf = j as f32;
                    let tap_row = [
                        ((jf + tap_dz[0]).round().clamp(0.0, gn_max) as usize) * gn,
                        ((jf + tap_dz[1]).round().clamp(0.0, gn_max) as usize) * gn,
                        ((jf + tap_dz[2]).round().clamp(0.0, gn_max) as usize) * gn,
                        ((jf + tap_dz[3]).round().clamp(0.0, gn_max) as usize) * gn,
                        ((jf + tap_dz[4]).round().clamp(0.0, gn_max) as usize) * gn,
                    ];
                    let w_row = &mut tile_w[lj * TILE..(lj + 1) * TILE];
                    for li in 0..TILE {
                        let i = ti + li;
                        let iflt = i as f32;
                        let y0 = self.ground[row + i] + self.h[row + i];
                        let (mut sum_s, mut max_s) = (0.0f32, -1.0f32);
                        for tp in 0..5 {
                            let si = (iflt + tap_dx[tp]).round().clamp(0.0, gn_max) as usize;
                            let sk = tap_row[tp] + si;
                            let s = clamp((self.ground[sk] + self.h[sk] - y0) / tap_d[tp], -1.0, 2.0);
                            sum_s += s;
                            max_s = max_s.max(s);
                        }
                        let occ = 0.5 * (sum_s * 0.2) + 0.5 * max_s;
                        let shelter = clamp(1.0 + wk3 * occ, 0.25, 4.0);
                        let w = (0.5 + h2(i as i32, j as i32)) * shelter;
                        w_row[li] = w;
                        sum += w as f64;
                    }
                }
                w_sum += sum;
            }
        }
        if w_sum > 0.0 && w_sum.is_finite() {
            let scale = total_kg_m2 / w_sum;
            let inv_rho = 1.0 / rho;
            #[cfg(feature = "parallel")]
            let parallel_apply = self.parallel && tiles >= n_tiles && n_tiles > 8;
            #[cfg(not(feature = "parallel"))]
            let parallel_apply = false;
            if parallel_apply {
                let band_len = TILE * gn;
                let mut tile_added = vec![0.0f64; n_tiles];
                #[cfg(feature = "parallel")]
                {
                    use rayon::prelude::*;
                    self.h
                        .chunks_exact_mut(band_len)
                        .zip(self.rho.chunks_exact_mut(band_len))
                        .zip(self.loose.chunks_exact_mut(band_len))
                        .zip(tile_added.chunks_exact_mut(nt))
                        .enumerate()
                        .par_bridge()
                        .for_each(|(tj, (((h_band, r_band), l_band), band_added))| {
                            for ti in 0..nt {
                                let t = tj * nt + ti;
                                let tile_w = &weights[t * TILE * TILE..(t + 1) * TILE * TILE];
                                let mut sum_add = 0.0f64;
                                for lj in 0..TILE {
                                    let row = lj * gn + ti * TILE;
                                    let w_row = &tile_w[lj * TILE..(lj + 1) * TILE];
                                    for li in 0..TILE {
                                        let k = row + li;
                                        let dm_m2 = scale * w_row[li] as f64;
                                        let dh = dm_m2 * inv_rho;
                                        let h0 = h_band[k] as f64;
                                        let m0 = h0 * r_band[k] as f64;
                                        let nh = h0 + dh;
                                        if nh > 0.0 && nh.is_finite() {
                                            let r1 = ((m0 + dm_m2) / nh) as f32;
                                            let h1 = nh as f32;
                                            sum_add += (h1 as f64 * r1 as f64 - m0) * area64;
                                            r_band[k] = r1;
                                            h_band[k] = h1;
                                            l_band[k] *= 0.98;
                                        }
                                    }
                                }
                                band_added[ti] = sum_add;
                            }
                        });
                }
                for ta in tile_added {
                    added += ta;
                }
                for &t in &picked {
                    self.dirty[t] = 1;
                }
            } else {
                for (p_idx, &t) in picked.iter().enumerate() {
                    let (ti, tj) = ((t % nt) * TILE, (t / nt) * TILE);
                    let base = p_idx * TILE * TILE;
                    let mut sum_add = 0.0f64;
                    for lj in 0..TILE {
                        let row = (tj + lj) * gn;
                        let w_row = base + lj * TILE;
                        for li in 0..TILE {
                            let k = row + ti + li;
                            let w = weights[w_row + li] as f64;
                            let dm_m2 = scale * w;
                            let dh = dm_m2 * inv_rho;
                            let h0 = self.h[k] as f64;
                            let m0 = h0 * self.rho[k] as f64;
                            let nh = h0 + dh;
                            if nh > 0.0 && nh.is_finite() {
                                let r1 = ((m0 + dm_m2) / nh) as f32;
                                let h1 = nh as f32;
                                sum_add += (h1 as f64 * r1 as f64 - m0) * area64;
                                self.rho[k] = r1;
                                self.h[k] = h1;
                                self.loose[k] *= 0.98;
                            }
                        }
                    }
                    added += sum_add;
                    self.dirty[t] = 1;
                }
            }
        }
        self.wind_picked = picked;
        self.wind_weights = weights;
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

/// Returns a `u32` bitmask of cells in a row (up to `TILE = 32`) that are steep enough against a
/// neighbour to slide, or that stand alone. Zero means the entire row is at rest.
#[inline(always)]
pub(crate) fn stir_mask<const W: usize>(sf: &[f32], q: usize, n: usize, steep: f32, lone: f32) -> u32 {
    const BIT: [u32; 32] = [
        1 << 0, 1 << 1, 1 << 2, 1 << 3, 1 << 4, 1 << 5, 1 << 6, 1 << 7,
        1 << 8, 1 << 9, 1 << 10, 1 << 11, 1 << 12, 1 << 13, 1 << 14, 1 << 15,
        1 << 16, 1 << 17, 1 << 18, 1 << 19, 1 << 20, 1 << 21, 1 << 22, 1 << 23,
        1 << 24, 1 << 25, 1 << 26, 1 << 27, 1 << 28, 1 << 29, 1 << 30, 1 << 31,
    ];
    let diag = steep * 1.414;
    if n == 32 {
        let s: &[f32; 32] = sf[q..q + 32].try_into().unwrap();
        let l: &[f32; 32] = sf[q - 1..q + 31].try_into().unwrap();
        let r: &[f32; 32] = sf[q + 1..q + 33].try_into().unwrap();
        let u: &[f32; 32] = sf[q - W..q - W + 32].try_into().unwrap();
        let d: &[f32; 32] = sf[q + W..q + W + 32].try_into().unwrap();
        let dr: &[f32; 32] = sf[q + W + 1..q + W + 33].try_into().unwrap();
        let dl: &[f32; 32] = sf[q + W - 1..q + W + 31].try_into().unwrap();
        let mut m = [0u32; 32];
        for i in 0..32 {
            let c = s[i];
            let cr = c - r[i];
            let cd = c - d[i];
            let a = (cr.abs() >= steep)
                | (cd.abs() >= steep)
                | ((c - dr[i]).abs() >= diag)
                | ((c - dl[i]).abs() >= diag);
            let b = (c - l[i] > lone) & (cr > lone) & (c - u[i] > lone) & (cd > lone);
            m[i] = 0u32.wrapping_sub((a | b) as u32) & BIT[i];
        }
        let mut acc = [0u32; 4];
        for k in 0..8 {
            let base = k * 4;
            acc[0] |= m[base];
            acc[1] |= m[base + 1];
            acc[2] |= m[base + 2];
            acc[3] |= m[base + 3];
        }
        return acc[0] | acc[1] | acc[2] | acc[3];
    }
    let (s, l, r, u) = (
        &sf[q..q + n],
        &sf[q - 1..q - 1 + n],
        &sf[q + 1..q + 1 + n],
        &sf[q - W..q - W + n],
    );
    let (d, dr, dl) = (
        &sf[q + W..q + W + n],
        &sf[q + W + 1..q + W + 1 + n],
        &sf[q + W - 1..q + W - 1 + n],
    );
    let mut mask = 0u32;
    for i in 0..n {
        let c = s[i];
        let cr = c - r[i];
        let cd = c - d[i];
        let a = ((cr.abs() >= steep)
            | (cd.abs() >= steep)
            | ((c - dr[i]).abs() >= diag)
            | ((c - dl[i]).abs() >= diag)) as u32;
        let b = ((c - l[i] > lone) & (cr > lone) & (c - u[i] > lone) & (cd > lone)) as u32;
        mask |= (a | b) << i;
    }
    mask
}

/// Slump one tile against its neighbours. Returns the largest move and how much crossed each border.
///
/// # Safety
/// Writes cells of tile `t` and one cell around it: nobody else may touch those meanwhile.
#[inline(never)]
unsafe fn slump<const WET: bool>(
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
    let steep = cell * min_tan;
    let lone = cell * 0.22;
    let diag_min = cell * 1.414 * min_tan;
    // SAFETY: the caller keeps others away; every index is inside the field because the outer ring of cells is left out.
    unsafe {
        let (ti, tj) = (t % nt, t / nt);
        let mut big = 0.0f32;
        let mut wake = [0.0f32; 9]; // how much crossed each border
        let (i0, j0) = ((ti * TILE).max(1), (tj * TILE).max(1));
        let (i1, j1) = (((ti + 1) * TILE).min(gn - 2), ((tj + 1) * TILE).min(gn - 2));
        let row_n = i1 - i0;
        let col_n = j1 - j0;
        if row_n == 0 || col_n == 0 {
            return (0.0, wake);
        }
        let mask_n = if row_n >= 32 { !0u32 } else { (1u32 << row_n) - 1 };
        // work on a local copy of the surface: most cells are rejected by four compares
        const W: usize = TILE + 2;
        let mut sf = [0.0f32; W * W];
        let (oi, oj) = (i0 - 1, j0 - 1);
        let cw = (i1 - oi + 1).min(W);
        let ch = (j1 - oj + 1).min(W);
        for j in 0..ch {
            let k = (oj + j) * gn + oi;
            let dst = j * W;
            for i in 0..cw {
                sf[dst + i] = *f.ground.add(k + i) + *f.h.add(k + i);
            }
        }
        let all_rows = if col_n >= 32 { !0u32 } else { (1u32 << col_n) - 1 };
        let mut dirty_rows = all_rows;
        let x_right_edge = (ti + 1) * TILE;
        let y_bot_edge = (tj + 1) * TILE;
        for pass in 0..passes {
            let mut pb = 0.0f32;
            let mut next_dirty = 0u32;
            let mut rbits = dirty_rows;
            while rbits != 0 {
                let rj = rbits.trailing_zeros() as usize;
                rbits &= rbits - 1;
                let j = j0 + rj;
                let mut pending = stir_mask::<W>(&sf, (j - oj) * W + 1, row_n, steep, lone);
                if pending == 0 {
                    continue;
                }
                let mut row_moved = false;
                let k_row = j * gn;
                let k_row_m = k_row & 127;
                let k1_row_m = (k_row + gn) & 127;
                let q_row = (j - oj) * W;
                let rn_row0 = (j & 127) * 128;
                let rn_row1 = ((j + 1) & 127) * 128;
                let jb = if j + 1 >= y_bot_edge { 2 } else { 1 };
                while pending != 0 {
                    let bi = pending.trailing_zeros() as usize;
                    pending &= pending - 1;
                    let i = i0 + bi;
                    let k = k_row + i;
                    let q = q_row + i - oi;
                    let ia_r = if i + 1 >= x_right_edge { 2 } else { 1 };
                    let ia_l = if i == ti * TILE { 0 } else { 1 };
                    // four axes, so piles come out round instead of as pyramids
                    let mut cell_moved = false;
                    for (nk, nq, ds, dmin, hix, hrx, wb) in [
                        (k + 1, q + 1, 1.0f32, steep, (k_row_m + i + 1) & 127, rn_row0, 3 + ia_r),
                        (k + gn, q + W, 1.0, steep, (k1_row_m + i) & 127, rn_row1, jb * 3 + 1),
                        (
                            k + gn + 1,
                            q + W + 1,
                            1.414,
                            diag_min,
                            (k1_row_m + i + 1) & 127,
                            rn_row1,
                            jb * 3 + ia_r,
                        ),
                        (
                            k + gn - 1,
                            q + W - 1,
                            1.414,
                            diag_min,
                            (k1_row_m + i - 1) & 127,
                            rn_row1,
                            jb * 3 + ia_l,
                        ),
                    ] {
                        let d = sf[q] - sf[nq];
                        if d.abs() < dmin {
                            continue;
                        }
                        let (hi, lo, hq, lq, d, ridx) = if d > 0.0 {
                            (k, nk, q, nq, d, rn_row0 + ((k_row_m + i) & 127))
                        } else {
                            (nk, k, nq, q, -d, hrx + hix)
                        };
                        let l = *f.loose.add(hi);
                        if l <= 0.1 && d < (cell * ds * bond) * 0.98 {
                            continue;
                        }
                        let flat = cell * ds * lerp(bond, loose_tan, smooth(0.1, 0.7, l));
                        if d < flat * 0.98 {
                            continue;
                        }
                        let lim = flat * rn[ridx];
                        let h_hi = *f.h.add(hi);
                        if d > lim * 1.10 && h_hi > 1e-4 {
                            // aim a little below the limit: slopes stop instead of creeping for minutes
                            let mv = ((d - lim * 0.90) * if ds > 1.0 { 0.30 } else { 0.45 }).min(h_hi);
                            let r = *f.rho.add(hi);
                            let h0 = *f.h.add(lo);
                            *f.h.add(hi) = h_hi - mv;
                            f.add_cell_mode::<WET>(lo, hi, mv, r, (l + 0.25).min(1.0));
                            *f.loose.add(lo) = (*f.loose.add(lo)).max(l * 0.8);
                            sf[hq] -= mv;
                            sf[lq] += *f.h.add(lo) - h0;
                            pb = pb.max(mv);
                            cell_moved = true;
                            wake[wb] = wake[wb].max(mv);
                        }
                    }
                    // a lone loose cell standing over all its neighbours topples at once
                    let (s, a, b, c, e) = (sf[q], sf[q - 1], sf[q + 1], sf[q - W], sf[q + W]);
                    let hk = *f.h.add(k);
                    let lk = *f.loose.add(k);
                    if s - a.max(b).max(c).max(e) > lone && lk > 0.4 {
                        let mv = ((s - (a + b + c + e) * 0.25) * 0.16).min(hk * 0.25);
                        if mv > 1e-5 {
                            let r = *f.rho.add(k);
                            *f.h.add(k) = hk - mv * 4.0;
                            sf[q] -= mv * 4.0;
                            for (n, m) in [
                                (k - 1, q - 1),
                                (k + 1, q + 1),
                                (k - gn, q - W),
                                (k + gn, q + W),
                            ] {
                                let h0 = *f.h.add(n);
                                f.add_cell_mode::<WET>(n, k, mv, r, lk);
                                sf[m] += *f.h.add(n) - h0;
                            }
                            pb = pb.max(mv);
                            cell_moved = true;
                        }
                    }
                    if cell_moved {
                        row_moved = true;
                        if bi < 31 {
                            pending |= (0b110u32 << bi) & mask_n;
                        }
                    }
                }
                if row_moved {
                    let lo = rj.saturating_sub(2);
                    let hi = (rj + 2).min(col_n - 1);
                    let span = hi - lo + 1;
                    let bits = if span >= 32 { !0u32 } else { (1u32 << span) - 1 };
                    next_dirty |= (bits << lo) & all_rows;
                }
            }
            big = big.max(pb);
            if pb < 4e-3 || pass + 1 == passes {
                break;
            }
            dirty_rows = next_dirty;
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
    #[cfg(test)]
    #[inline(always)]
    unsafe fn add_cell(&self, k: usize, from: usize, dh: f32, rho: f32, loose: f32) {
        // SAFETY: caller upholds `add_cell_mode` contract.
        unsafe {
            if self.liq.is_null() {
                self.add_cell_mode::<false>(k, from, dh, rho, loose);
            } else {
                self.add_cell_mode::<true>(k, from, dh, rho, loose);
            }
        }
    }
    #[inline(always)]
    unsafe fn add_cell_mode<const WET: bool>(
        &self,
        k: usize,
        from: usize,
        dh: f32,
        rho: f32,
        loose: f32,
    ) {
        // SAFETY: the caller owns cells `k` and `from`.
        unsafe {
            let h = *self.h.add(k);
            let nh = h + dh;
            if nh.is_finite() && nh > 1e-6 {
                let rk = *self.rho.add(k);
                if WET {
                    // the water goes along
                    let (a, b) = (h * rk, dh * rho);
                    let denom = a + b;
                    if denom > 0.0 && denom.is_finite() {
                        *self.liq.add(k) =
                            (a * *self.liq.add(k) + b * *self.liq.add(from)) / denom;
                    }
                }
                *self.rho.add(k) = (h * rk + dh * rho) / nh;
                let w = clamp(dh / 0.004, 0.0, 1.0);
                *self.loose.add(k) = (*self.loose.add(k)).max(loose * w).min(1.0);
                *self.h.add(k) = nh;
            }
        }
    }
}

#[cfg(test)]
mod perf_tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn bench_field_relax_and_snowfall() {
        let g = Grid::new(2048, 0.02); // 64 x 64 = 4096 tiles
        let mut f = Field::new(g);
        f.reset(-6.0);

        // Quiescent relax: 0 active tiles on a 4096-tile field.
        let t0 = Instant::now();
        let mut total_moving = 0usize;
        for _ in 0..5000 {
            total_moving += f.relax(256);
        }
        let quiescent_ms = t0.elapsed().as_secs_f64() * 1e3;
        assert_eq!(total_moving, 0);

        // Sparse active relax: 1 freshly deposited pile (2-4 active tiles) on a 4096-tile field.
        let mut f_sparse = Field::new(g);
        f_sparse.reset(-6.0);
        f_sparse.deposit(0.0, 0.0, 8.0, 0.14, 0.14, 0.0, 200.0, 1.0, 0.3);
        let t1 = Instant::now();
        let mut sparse_steps = 0usize;
        for _ in 0..400 {
            f_sparse.deposit(0.0, 0.0, 0.25, 0.10, 0.10, 0.0, 200.0, 1.0, 0.2);
            sparse_steps += f_sparse.relax(256);
        }
        let sparse_ms = t1.elapsed().as_secs_f64() * 1e3;
        assert!(sparse_steps > 0);

        // Parallel sparse relax: 64 active tiles on a 4096-tile field.
        let mut f_par = Field::new(g);
        f_par.reset(-6.0);
        f_par.parallel = true;
        for k in 0..64 {
            let x = ((k % 8) as f32 - 3.5) * 4.0;
            let z = ((k / 8) as f32 - 3.5) * 4.0;
            f_par.deposit(x, z, 6.0, 0.12, 0.12, 0.0, 200.0, 1.0, 0.2);
        }
        let t2 = Instant::now();
        let mut par_moving = 0usize;
        for _ in 0..40 {
            par_moving += f_par.relax(256);
        }
        let par_ms = t2.elapsed().as_secs_f64() * 1e3;

        // Wind snowfall on 64 tiles.
        let mut rng = Rng(12345);
        let t3 = Instant::now();
        let mut added = 0.0;
        for _ in 0..20 {
            added += f_sparse.snowfall_wind(0.05, &mut rng, 64, [5.0, -2.0]);
        }
        let wind_ms = t3.elapsed().as_secs_f64() * 1e3;
        assert!(added > 0.0);

        println!(
            "[BENCH field] quiescent_5000={quiescent_ms:.3}ms sparse_400={sparse_ms:.3}ms par64_40={par_ms:.3}ms (moving={par_moving}) wind64_20={wind_ms:.3}ms"
        );
    }

    #[test]
    fn active_bitmask_matches_full_scan_and_guards_nonfinite() {
        // Verify active_words/active_count invariants across wrap-around cursors and non-power-of-two grid.
        let g = Grid::new(96, 0.02); // 3 x 3 = 9 tiles (non-multiple of 64)
        let mut f = Field::new(g);
        f.reset(-6.0);
        assert_eq!(f.active_count, 0);
        assert_eq!(f.relax(16), 0);

        // Non-finite inputs (and zero/negative sizes, masses, pressures) must be harmless no-ops leaving every cell finite.
        let m0 = f.mass();
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let _ = f.deposit(0.0, 0.0, bad, 0.1, 0.1, 0.0, 200.0, 1.0, 0.2);
            let _ = f.deposit(bad, 0.0, 1.0, 0.1, 0.1, 0.0, 200.0, 1.0, 0.2);
            let _ = f.deposit(0.0, 0.0, 1.0, 0.1, 0.1, 0.0, bad, 1.0, 0.2);
            let _ = f.stamp_foot(bad, 0.0, 0.0, 0.3, 0.1, 40.0, 1);
            let _ = f.stamp_foot(0.0, 0.0, 0.0, bad, 0.1, 40.0, 1);
            let _ = f.carve(0.0, 0.0, 0.0, bad, 0.1, 0.1, 0.0, 0.5);
            let _ = f.carve_quad(0.0, 0.0, 0.0, bad, 0.1, 0.0, 0.01, 0.0);
            let _ = f.plough(0.0, 0.0, bad, 0.1, 0.1, 0.0, 0.5, 0.1);
            let _ = f.plough(0.0, 0.0, 0.2, 0.0, bad, 0.0, 0.5, 0.1);
            let _ = f.apply_contact(&foreplay_ground::GroundContact::foot(
                [bad, 0.0],
                0.0,
                [0.1, 0.05],
                40.0,
            ));
            let _ = f.apply_contact(&foreplay_ground::GroundContact::foot(
                [0.0, 0.0],
                0.0,
                [0.1, 0.05],
                bad,
            ));
            let mut rng = Rng(1);
            f.snowfall(bad, &mut rng, 4);
            let _ = f.snowfall_wind(bad, &mut rng, 4, [bad, 1.0]);
        }
        for bad in [0.0, -5.0] {
            let _ = f.deposit(0.0, 0.0, bad, 0.1, 0.1, 0.0, 200.0, 1.0, 0.2);
            let _ = f.deposit(0.0, 0.0, 1.0, 0.1, 0.1, 0.0, bad, 1.0, 0.2);
            let _ = f.stamp_foot(0.0, 0.0, 0.0, bad, 0.1, 40.0, 1);
            let _ = f.carve(0.0, 0.0, 0.0, bad, 0.1, 0.1, 0.0, 0.5);
            let _ = f.carve_quad(0.0, 0.0, 0.0, bad, 0.1, 0.0, 0.01, 0.0);
            let _ = f.plough(0.0, 0.0, 0.2, 0.0, bad, 0.0, 0.5, 0.1);
            let _ = f.apply_contact(&foreplay_ground::GroundContact::foot(
                [0.0, 0.0],
                0.0,
                [0.1, 0.05],
                bad,
            ));
            let mut rng = Rng(1);
            f.snowfall(bad, &mut rng, 4);
            let _ = f.snowfall_wind(bad, &mut rng, 4, [1.0, 1.0]);
        }
        assert_eq!(f.mass(), m0);
        for t in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let p = props(t);
            assert!(p.fresh_rho.is_finite() && p.cohesion.is_finite() && p.repose_tan.is_finite());
            assert!(rho_for_pressure(t).is_finite());
        }
        assert!(f.h.iter().chain(&f.rho).chain(&f.loose).all(|v| v.is_finite()));

        // Cells::add_cell zero-density water guard (prevents 0.0 / 0.0 = NaN).
        f.liq = vec![0.2; f.h.len()];
        f.h[5] = 0.0;
        f.rho[5] = 0.0;
        let c = Cells::of(&mut f);
        // SAFETY: `f` is uniquely borrowed and indices 5 and 6 are in bounds of `f.h`.
        unsafe {
            c.add_cell(5, 6, 0.01, 0.0, 0.5);
        }
        assert!(f.liq[5].is_finite());
        assert!(f.rho[5].is_finite());

        // Deposit across tiles, verify bitmask count matches `active` byte slice on every step.
        f.liq.clear();
        for (x, z) in [(-0.6, -0.6), (0.0, 0.0), (0.6, 0.6)] {
            f.deposit(x, z, 3.0, 0.12, 0.12, 0.0, 200.0, 1.0, 0.2);
        }
        for _ in 0..40 {
            let expect = f.active.iter().filter(|&&a| a != 0).count();
            assert_eq!(f.active_count, expect);
            let mut bits = 0usize;
            for &w in &f.active_words {
                bits += w.count_ones() as usize;
            }
            assert_eq!(bits, expect);
            if f.relax(2) == 0 && f.active_count == 0 {
                break;
            }
        }
        // Verify sequential vs parallel active-bitmask parity.
        let run = |par: bool| {
            let mut s = Field::new(Grid::new(192, 0.02));
            s.reset(-8.0);
            s.parallel = par;
            for i in 0..9 {
                let x = ((i % 3) as f32 - 1.0) * 1.1;
                let z = ((i / 3) as f32 - 1.0) * 1.1;
                s.deposit(x, z, 4.0, 0.1, 0.1, 0.0, 200.0, 1.0, 0.25);
            }
            for _ in 0..12 {
                s.relax(6);
            }
            s
        };
        let (a, b) = (run(false), run(true));
        assert_eq!(a.h, b.h);
        assert_eq!(a.rho, b.rho);
        assert_eq!(a.loose, b.loose);
        assert_eq!(a.active, b.active);
        assert_eq!(a.active_count, b.active_count);
    }

    /// Exact un-skipped reference matching `slump` with `sf[q]` re-read on every axis transfer
    /// and every row visited on every pass.
    unsafe fn slump_no_skip_ref(
        g: Grid,
        f: Cells,
        t: usize,
        loose_tan: f32,
        passes: usize,
        rn: &[f32],
    ) {
        let Grid { gn, cell, nt, .. } = g;
        let bond = 5.5f32;
        let min_tan = loose_tan * 0.98;
        let cell_min_tan = cell * min_tan;
        let cell_lone = cell * 0.22;
        let cell_diag = cell * 1.414;
        let diag_min_tan = cell_diag * min_tan;
        // SAFETY: caller ensures exclusive access to tile `t` and its 1-cell border, and all indices stay in bounds.
        unsafe {
            let (ti, tj) = (t % nt, t / nt);
            let (i0, j0) = ((ti * TILE).max(1), (tj * TILE).max(1));
            let (i1, j1) = (((ti + 1) * TILE).min(gn - 2), ((tj + 1) * TILE).min(gn - 2));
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
                    for i in i0..i1 {
                        let k = j * gn + i;
                        let q = (j - oj) * W + i - oi;
                        for (nk, nq, ds, ni, nj, thr, cell_ds) in [
                            (k + 1, q + 1, 1.0f32, i + 1, j, cell_min_tan, cell),
                            (k + gn, q + W, 1.0, i, j + 1, cell_min_tan, cell),
                            (k + gn + 1, q + W + 1, 1.414, i + 1, j + 1, diag_min_tan, cell_diag),
                            (k + gn - 1, q + W - 1, 1.414, i - 1, j + 1, diag_min_tan, cell_diag),
                        ] {
                            let d = sf[q] - sf[nq];
                            if d.abs() < thr {
                                continue;
                            }
                            let (hi, lo, hq, lq, d, hi_i, hi_j) = if d > 0.0 {
                                (k, nk, q, nq, d, i, j)
                            } else {
                                (nk, k, nq, q, -d, ni, nj)
                            };
                            let l = *f.loose.add(hi);
                            if l <= 0.1 && d < (cell_ds * bond) * 0.98 {
                                continue;
                            }
                            let flat = cell_ds * lerp(bond, loose_tan, smooth(0.1, 0.7, l));
                            if d < flat * 0.98 {
                                continue;
                            }
                            let lim = flat * rn[(hi_j & 127) * 128 + (hi_i & 127)];
                            let h_hi = *f.h.add(hi);
                            if d > lim * 1.10 && h_hi > 1e-4 {
                                let mv = ((d - lim * 0.90) * if ds > 1.0 { 0.30 } else { 0.45 }).min(h_hi);
                                let r = *f.rho.add(hi);
                                let h0 = *f.h.add(lo);
                                *f.h.add(hi) = h_hi - mv;
                                f.add_cell_mode::<false>(lo, hi, mv, r, (l + 0.25).min(1.0));
                                *f.loose.add(lo) = (*f.loose.add(lo)).max(l * 0.8);
                                sf[hq] -= mv;
                                sf[lq] += *f.h.add(lo) - h0;
                                pb = pb.max(mv);
                            }
                        }
                        let (s, a, b, c, e) = (sf[q], sf[q - 1], sf[q + 1], sf[q - W], sf[q + W]);
                        let hk = *f.h.add(k);
                        let lk = *f.loose.add(k);
                        if s - a.max(b).max(c).max(e) > cell_lone && lk > 0.4 {
                            let mv = ((s - (a + b + c + e) * 0.25) * 0.16).min(hk * 0.25);
                            if mv > 1e-5 {
                                let r = *f.rho.add(k);
                                *f.h.add(k) = hk - mv * 4.0;
                                sf[q] -= mv * 4.0;
                                for (n, m) in [(k - 1, q - 1), (k + 1, q + 1), (k - gn, q - W), (k + gn, q + W)] {
                                    let h0 = *f.h.add(n);
                                    f.add_cell_mode::<false>(n, k, mv, r, lk);
                                    sf[m] += *f.h.add(n) - h0;
                                }
                                pb = pb.max(mv);
                            }
                        }
                    }
                }
                if pb < 4e-3 || pass + 1 == passes {
                    break;
                }
            }
        }
    }

    #[test]
    fn slump_rereads_surface_and_invalidates_neighbor_rows() {
        let g = Grid::new(32, 0.02);
        let make = || {
            let mut f = Field::new(g);
            f.rho.fill(200.0);
            f.loose.fill(1.0);
            f.h.fill(0.05);
            // Raised loose pillar triggering multi-axis transfer + lone-cell topple.
            f.h[10 * g.gn + 10] = 0.40;
            // Marginal neighbor step two rows above (row 8 -> row 9) that wakes when row 9 rises.
            f.h[8 * g.gn + 10] = 0.072;
            // Second raised pair near row 14 to exercise multi-pass dependency propagation.
            f.h[14 * g.gn + 18] = 0.25;
            f.h[16 * g.gn + 18] = 0.01;
            f
        };
        let rn = vec![1.0f32; 128 * 128];
        let (mut fa, fb) = (make(), make());
        for passes in [1, 3] {
            let (mut a, mut b) = (make(), make());
            // SAFETY: `a` and `b` are uniquely owned single-tile test fields.
            unsafe {
                slump::<false>(g, Cells::of(&mut a), 0, 0.65, passes, &rn);
                slump_no_skip_ref(g, Cells::of(&mut b), 0, 0.65, passes, &rn);
            }
            assert_eq!(a.h, b.h, "passes={passes}: depth mismatch vs no-skip ref");
            assert_eq!(a.loose, b.loose, "passes={passes}: loose mismatch");
        }
        // Sanity check that the lone topple actually moved snow.
        // SAFETY: `fa` is uniquely owned and tile 0 is in bounds of `g`.
        unsafe {
            slump::<false>(g, Cells::of(&mut fa), 0, 0.65, 3, &rn);
        }
        assert!(fa.h[10 * g.gn + 10] < fb.h[10 * g.gn + 10]);
    }
}
