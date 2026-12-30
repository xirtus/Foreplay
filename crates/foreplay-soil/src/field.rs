//! The soil field: square columns, each holding the forest-floor layers top down, a heap of turned
//! (dug and thrown) soil on top, partly buried stones and the wetness of its surface.
//!
//! Like the sand and snow fields, every operator moves mass and the books are read back from
//! what the cells hold ([`Soil::mass`]), so rounding never drifts. Each layer keeps its mass
//! (kg/m^2) and its present thickness; a step crushes thickness without losing mass, and moss
//! springs most of it back over the next minutes.
use crate::horizon::{ALL, Horizon, LAYERS};
use foreplay_lattice::util::{Rng, clamp, fbm2, lerp, smooth, vn2};
use foreplay_wetness::Wet;

/// Turned soil lies looser than in place: a dug spadeful bulks up by about a third.
pub const BULK: f32 = 0.75;

const INV_TURNED_RHO: [f32; LAYERS] = [
    1.0 / (Horizon::Moss.stuff().rho * BULK),
    1.0 / (Horizon::Litter.stuff().rho * BULK),
    1.0 / (Horizon::Humus.stuff().rho * BULK),
    1.0 / (Horizon::Topsoil.stuff().rho * BULK),
    1.0 / (Horizon::Subsoil.stuff().rho * BULK),
];

/// What a spade lifts or a heap holds: dry kg of each horizon.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Spoil {
    pub kg: [f32; LAYERS],
}
impl Spoil {
    pub fn total(&self) -> f32 {
        self.kg.iter().sum()
    }
    pub fn add(&mut self, o: &Spoil) {
        for i in 0..LAYERS {
            self.kg[i] += o.kg[i];
        }
    }
    /// Organic share of the dry mass: turned soil darkens with it.
    pub fn organic(&self) -> f32 {
        let t = self.total();
        if t <= 0.0 {
            return 0.0;
        }
        let mut o = 0.0;
        for h in ALL {
            o += self.kg[h.index()] * h.stuff().organic;
        }
        o / t
    }
    /// Loose volume (m^3) it takes up once turned.
    #[inline(always)]
    pub fn volume(&self) -> f32 {
        self.kg[0] * INV_TURNED_RHO[0]
            + self.kg[1] * INV_TURNED_RHO[1]
            + self.kg[2] * INV_TURNED_RHO[2]
            + self.kg[3] * INV_TURNED_RHO[3]
            + self.kg[4] * INV_TURNED_RHO[4]
    }
}

/// A stone half sunk in the floor: an ellipsoid, flattened, with its centre below the surface.
#[derive(Clone, Copy, Debug)]
pub struct Stone {
    pub x: f32,
    pub z: f32,
    pub y: f32,
    pub r: f32,
    pub flat: f32,
}

/// The forest floor over a square of `n` x `n` columns `cell` metres wide.
#[derive(Debug)]
pub struct Soil {
    pub n: usize,
    pub cell: f32,
    /// World x, z of the corner of column (0, 0).
    pub origin: (f32, f32),
    /// Top of the parent rock under each column.
    pub bed: Vec<f32>,
    /// Dry mass of each layer in place (kg/m^2).
    pub kg: Vec<[f32; LAYERS]>,
    /// Present thickness of each layer in place (m); crushing lowers it, not the mass.
    pub t: Vec<[f32; LAYERS]>,
    /// Turned soil lying on top: dry kg/m^2 of each horizon it came from.
    pub turned: Vec<Spoil>,
    /// How much the turned soil has been trodden down (0 loose .. 0.2 packed).
    pub packed: Vec<f32>,
    /// Surface wetness.
    pub wet: Vec<Wet>,
    /// Top of a stone in this column (absolute y), or `f32::MIN`.
    pub stone: Vec<f32>,
    pub stones: Vec<Stone>,
    /// Surface height, kept up to date by every operator.
    pub top: Vec<f32>,
    /// Where each layer's base lies (moss, litter, humus, topsoil), as laid down and as crushed.
    /// Digging leaves them where they were, so the walls of a pit show the layers by height.
    pub bands: Vec<[f32; 4]>,
    /// Whether a column has been dug into.
    pub dug: Vec<bool>,
    /// Water lying in hollows deeper than any film (puddles), m.
    pub pond: Vec<f32>,
    /// Water that soaked through the surface into the soil below it (m).
    pub deep: Vec<f32>,
    pub rng: Rng,
}

/// The shared random numbers do not copy themselves, so this names every field.
impl Clone for Soil {
    fn clone(&self) -> Soil {
        Soil {
            n: self.n,
            cell: self.cell,
            origin: self.origin,
            bed: self.bed.clone(),
            kg: self.kg.clone(),
            t: self.t.clone(),
            turned: self.turned.clone(),
            packed: self.packed.clone(),
            wet: self.wet.clone(),
            stone: self.stone.clone(),
            stones: self.stones.clone(),
            top: self.top.clone(),
            bands: self.bands.clone(),
            dug: self.dug.clone(),
            pond: self.pond.clone(),
            deep: self.deep.clone(),
            rng: Rng(self.rng.0),
        }
    }
}

/// Natural thickness of `kg` of horizon `h` in place.
#[inline(always)]
fn natural(h: Horizon, kg: f32) -> f32 {
    kg / h.stuff().rho
}

impl Soil {
    #[inline(always)]
    pub fn idx(&self, i: usize, j: usize) -> usize {
        j * self.n + i
    }
    /// Centre of column (i, j).
    pub fn centre(&self, i: usize, j: usize) -> (f32, f32) {
        (
            self.origin.0 + (i as f32 + 0.5) * self.cell,
            self.origin.1 + (j as f32 + 0.5) * self.cell,
        )
    }
    /// Column under world (x, z), if inside.
    pub fn at(&self, x: f32, z: f32) -> Option<(usize, usize)> {
        let fi = (x - self.origin.0) / self.cell;
        let fj = (z - self.origin.1) / self.cell;
        if fi < 0.0 || fj < 0.0 {
            return None;
        }
        let (i, j) = (fi as usize, fj as usize);
        (i < self.n && j < self.n).then_some((i, j))
    }
    pub fn size(&self) -> f32 {
        self.n as f32 * self.cell
    }
    /// Top of the layers in place (under any turned soil).
    pub fn in_place_top(&self, k: usize) -> f32 {
        self.bed[k] + self.t[k].iter().sum::<f32>()
    }
    /// Loose thickness of the turned soil.
    pub fn turned_depth(&self, k: usize) -> f32 {
        self.turned[k].volume() * (1.0 - self.packed[k])
    }
    fn set_bands(&mut self, k: usize) {
        let t = self.t[k];
        let b3 = self.bed[k] + t[4];
        let b2 = b3 + t[3];
        let b1 = b2 + t[2];
        let b0 = b1 + t[1];
        self.bands[k] = [b0, b1, b2, b3];
    }
    fn refresh(&mut self, k: usize) {
        let soil = self.in_place_top(k) + self.turned_depth(k);
        self.top[k] = soil.max(self.stone[k]);
    }
    /// The horizon at the surface of a column (stones aside): what the rain falls on.
    pub fn surface_horizon(&self, k: usize) -> Horizon {
        if self.turned[k].total() > 0.05 {
            // a heap of turned soil sheds water like the topsoil it mostly is
            return Horizon::Topsoil;
        }
        for h in ALL {
            if self.t[k][h.index()] > 0.002 {
                return h;
            }
        }
        Horizon::Subsoil
    }
    /// Height of the surface at a world point, bilinear between column centres.
    pub fn height(&self, x: f32, z: f32) -> f32 {
        let fi = clamp(
            (x - self.origin.0) / self.cell - 0.5,
            0.0,
            self.n as f32 - 1.001,
        );
        let fj = clamp(
            (z - self.origin.1) / self.cell - 0.5,
            0.0,
            self.n as f32 - 1.001,
        );
        let (i, j) = (fi as usize, fj as usize);
        let (u, v) = (fi - i as f32, fj - j as f32);
        let a = self.top[self.idx(i, j)];
        let b = self.top[self.idx(i + 1, j)];
        let c = self.top[self.idx(i, j + 1)];
        let d = self.top[self.idx(i + 1, j + 1)];
        lerp(lerp(a, b, u), lerp(c, d, u), v)
    }

    /// A patch of damp temperate forest floor `n` columns across, `cell` metres each, centred on
    /// the origin. Moss takes the stable, shaded humps and the stones; leaves drift into the
    /// hollows; a trodden path, if asked for, has lost its litter and shows the humus and loam.
    pub fn forest(n: usize, cell: f32, seed: u32, path: bool) -> Soil {
        let half = n as f32 * cell * 0.5;
        let mut s = Soil {
            n,
            cell,
            origin: (-half, -half),
            bed: vec![0.0; n * n],
            kg: vec![[0.0; LAYERS]; n * n],
            t: vec![[0.0; LAYERS]; n * n],
            turned: vec![Spoil::default(); n * n],
            packed: vec![0.0; n * n],
            wet: vec![Wet::default(); n * n],
            stone: vec![f32::MIN; n * n],
            stones: Vec::new(),
            top: vec![0.0; n * n],
            bands: vec![[0.0; 4]; n * n],
            dug: vec![false; n * n],
            pond: vec![0.0; n * n],
            deep: vec![0.0; n * n],
            rng: Rng(seed.wrapping_mul(2654435761).wrapping_add(1)),
        };
        let o = seed as f32 * 13.37;
        // a few old stumps rotted to mounds, which moss loves
        let mut mounds = Vec::new();
        for _ in 0..3 {
            let (x, z) = (s.rng.s() * half * 0.8, s.rng.s() * half * 0.8);
            mounds.push((x, z, 0.35 + 0.35 * s.rng.f(), 0.05 + 0.07 * s.rng.f()));
        }
        // stones: half sunk, the larger ones mossed over
        let count = (n as f32 * cell * n as f32 * cell * 0.9) as usize;
        for _ in 0..count {
            let r = 0.05 + 0.22 * s.rng.f() * s.rng.f();
            let (x, z) = (s.rng.s() * half * 0.92, s.rng.s() * half * 0.92);
            s.stones.push(Stone {
                x,
                z,
                y: 0.0,
                r,
                flat: 0.45 + 0.35 * s.rng.f(),
            });
        }
        let path_at = |x: f32, z: f32| -> f32 {
            if !path {
                return 0.0;
            }
            // a footpath winding across the patch, worn in the middle
            let c = 0.35 * (x * 0.9 + 0.6).sin() + 0.12 * vn2(x * 1.3 + o, 3.0);
            let d = (z - c).abs();
            smooth(0.42, 0.18, d + 0.06 * vn2(x * 6.0, z * 6.0 + o))
        };
        for j in 0..n {
            for i in 0..n {
                let k = s.idx(i, j);
                let (x, z) = s.centre(i, j);
                // ground shape: a gentle fall, swells and hollows, the mounds
                let macro_fbm = 0.09 * fbm2(x * 0.35 + o, z * 0.35 - o, 4);
                let mut y = 0.04 * x - 0.02 * z
                    + macro_fbm
                    + 0.015 * fbm2(x * 2.1 - o, z * 2.1, 3);
                let mut mound = 0.0f32;
                for &(mx, mz, mr, mh) in &mounds {
                    let dx = x - mx;
                    let dz = z - mz;
                    let d2 = dx * dx + dz * dz;
                    let mr2 = mr * mr;
                    if d2 >= mr2 {
                        continue;
                    }
                    let d = (d2 / mr2).sqrt();
                    let m = smooth(1.0, 0.0, d);
                    y += mh * m * m * (1.0 + 0.3 * vn2(x * 7.0, z * 7.0));
                    mound = mound.max(m);
                }
                // curvature tells hollow from hump at a hand's scale
                let hollow = clamp(-macro_fbm * 9.0 + 0.5 * vn2(x * 0.8 - o, z * 0.8), -1.0, 1.0);
                let worn = path_at(x, z);
                let chart = 0.55 * vn2(x * 0.7 + o, z * 0.7)
                    + 0.30 * vn2(x * 2.3, z * 2.3 - o)
                    + 0.15 * vn2(x * 7.0 + o, z * 7.0);
                let moss = smooth(0.05, 0.35, chart - 0.35 * hollow + 0.8 * mound) * (1.0 - worn);
                let cushion = 0.5 + 0.5 * vn2(x * 9.0 - o, z * 9.0 + o);
                let t_moss = moss * (0.012 + 0.026 * cushion);
                let leaves = 0.5 + 0.5 * vn2(x * 1.6 - o, z * 1.6 + 2.0);
                let t_litter = lerp(
                    0.008 + 0.030 * leaves + 0.025 * smooth(0.0, 0.8, hollow),
                    0.004,
                    moss,
                ) * (1.0 - 0.95 * worn);
                let t_humus =
                    (0.035 + 0.03 * vn2(x * 1.1, z * 1.1 + o) + 0.02 * smooth(0.0, 1.0, hollow))
                        * (1.0 - 0.55 * worn);
                let t_top = 0.17 + 0.05 * vn2(x * 0.5 + o, z * 0.5);
                let t_sub = 0.40 + 0.08 * vn2(x * 0.3, z * 0.3 - o);
                let th = [t_moss, t_litter, t_humus, t_top, t_sub];
                // a path is trodden down: its layers lie denser than their natural thickness
                let squash = [1.0, 1.0, 1.0 - 0.35 * worn, 1.0 - 0.10 * worn, 1.0];
                let total: f32 = th.iter().sum();
                y -= 0.012 * worn;
                s.bed[k] = y - total;
                for h in ALL {
                    let q = h.index();
                    s.kg[k][q] = th[q] * h.stuff().rho;
                    s.t[k][q] = th[q] * squash[q];
                }
                // damp under the canopy, wetter in the hollows and in the moss
                s.wet[k].sat = clamp(0.22 + 0.12 * hollow + 0.18 * moss, 0.05, 0.6);
            }
        }
        for k in 0..n * n {
            let it = s.in_place_top(k);
            s.top[k] = it;
            s.set_bands(k);
        }
        // seat the stones: each sinks to 30..70% of its height below the surface it lands on
        for st in s.stones.iter_mut() {
            let (i, j) = match s_at(st.x, st.z, s.origin, cell, n) {
                Some(c) => c,
                None => continue,
            };
            let ground = s.top[j * n + i];
            st.y = ground - st.r * st.flat * (0.1 + 0.4 * h_frac(st.x, st.z));
        }
        for st in s.stones.clone() {
            s.stamp_stone(&st);
        }
        for k in 0..n * n {
            s.refresh(k);
        }
        s
    }

    fn stamp_stone(&mut self, st: &Stone) {
        let n = self.n;
        let lo_i = ((st.x - st.r - self.origin.0) / self.cell).floor().max(0.0) as usize;
        let hi_i = (((st.x + st.r - self.origin.0) / self.cell).ceil() as usize).min(n - 1);
        let lo_j = ((st.z - st.r - self.origin.1) / self.cell).floor().max(0.0) as usize;
        let hi_j = (((st.z + st.r - self.origin.1) / self.cell).ceil() as usize).min(n - 1);
        for j in lo_j..=hi_j {
            for i in lo_i..=hi_i {
                let (x, z) = self.centre(i, j);
                // a lumpy ellipsoid
                let a = (z - st.z).atan2(x - st.x);
                let r = st.r
                    * (1.0
                        + 0.12 * (3.0 * a + st.x * 9.0).sin()
                        + 0.07 * (5.0 * a + st.z * 7.0).cos());
                let d2 = ((x - st.x).powi(2) + (z - st.z).powi(2)) / (r * r);
                if d2 >= 1.0 {
                    continue;
                }
                let h = st.y + st.r * st.flat * (1.0 - d2).sqrt();
                let k = self.idx(i, j);
                self.stone[k] = self.stone[k].max(h);
            }
        }
    }

    /// Dry mass of every horizon on the patch, read back from the cells (kg).
    pub fn mass(&self) -> [f64; LAYERS] {
        let a = (self.cell * self.cell) as f64;
        let mut m = [0.0f64; LAYERS];
        for k in 0..self.n * self.n {
            for (q, mq) in m.iter_mut().enumerate() {
                *mq += (self.kg[k][q] as f64 + self.turned[k].kg[q] as f64) * a;
            }
        }
        m
    }
    /// Water on and in the surface (m^3): pores, film and puddles.
    pub fn water(&self) -> f64 {
        let a = (self.cell * self.cell) as f64;
        let mut w = 0.0f64;
        for k in 0..self.n * self.n {
            let m = crate::horizon::wetness(self.surface_horizon(k));
            w += (self.wet[k].sat * m.pore_m + self.wet[k].film + self.pond[k] + self.deep[k])
                as f64
                * a;
        }
        w
    }

    /// Cells within `r` of (x, z), with their distance.
    fn disc(&self, x: f32, z: f32, r: f32) -> Vec<(usize, f32)> {
        let mut out = Vec::new();
        if !(x.is_finite() && z.is_finite() && r.is_finite() && r > 0.0 && self.cell > 0.0) {
            return out;
        }
        let n = self.n as i64;
        let ci = ((x - self.origin.0) / self.cell) as i64;
        let cj = ((z - self.origin.1) / self.cell) as i64;
        let reach = ((r / self.cell).ceil() as i64).saturating_add(1);
        let r2 = r * r;
        for j in cj.saturating_sub(reach).max(0)..=cj.saturating_add(reach).min(n - 1) {
            for i in ci.saturating_sub(reach).max(0)..=ci.saturating_add(reach).min(n - 1) {
                let (cx, cz) = self.centre(i as usize, j as usize);
                let dx = cx - x;
                let dz = cz - z;
                let d2 = dx * dx + dz * dz;
                if d2 < r2 {
                    out.push((self.idx(i as usize, j as usize), d2.sqrt()));
                }
            }
        }
        out
    }

    /// Take `dh` metres off the top of column `k`: turned soil first, then the layers in place.
    /// Returns what came off.
    fn take(&mut self, k: usize, mut dh: f32) -> Spoil {
        let mut got = Spoil::default();
        // the turned heap
        let tv = self.turned_depth(k);
        if tv > 0.0 && dh > 0.0 {
            let f = (dh / tv).min(1.0);
            for q in 0..LAYERS {
                let m = self.turned[k].kg[q] * f;
                got.kg[q] += m;
                self.turned[k].kg[q] -= m;
            }
            dh -= tv * f;
        }
        for q in 0..LAYERS {
            if dh <= 0.0 {
                break;
            }
            let t = self.t[k][q];
            if t <= 0.0 {
                continue;
            }
            let f = (dh / t).min(1.0);
            let m = self.kg[k][q] * f;
            got.kg[q] += m;
            self.kg[k][q] -= m;
            self.t[k][q] -= t * f;
            if f >= 1.0 {
                self.kg[k][q] = 0.0;
                self.t[k][q] = 0.0;
            }
            dh -= t * f;
        }
        got
    }

    /// Dig a bowl `depth` deep and `r` wide at (x, z), like a spade or a trowel. The walls of
    /// damp soil stand; what comes out is returned, kg by horizon. A dug column shows its layers
    /// on the walls (the shader reads them by height).
    pub fn dig(&mut self, x: f32, z: f32, r: f32, depth: f32) -> Spoil {
        let mut got = Spoil::default();
        let rim = self.height(x, z);
        // a stone the pit reaches comes out with the spoil (it is set aside, not soil)
        let before = self.stones.len();
        self.stones
            .retain(|st| ((st.x - x).powi(2) + (st.z - z).powi(2)).sqrt() > r + st.r * 1.3);
        if self.stones.len() != before {
            self.stone.iter_mut().for_each(|v| *v = f32::MIN);
            for st in self.stones.clone() {
                self.stamp_stone(&st);
            }
            for k in 0..self.n * self.n {
                self.refresh(k);
            }
        }
        for (k, d) in self.disc(x, z, r) {
            let (cx, cz) = self.centre(k % self.n, k / self.n);
            let u = d / (r * (1.0 + 0.10 * vn2(cx * 23.0, cz * 23.0)));
            // a flat-bottomed pit with steep walls whose lip has crumbled a little
            let floor = rim - depth * smooth(1.0, 0.72, u) * (1.0 - 0.15 * smooth(0.80, 1.0, u));
            let soil_top = self.in_place_top(k) + self.turned_depth(k);
            let cut = soil_top - floor.max(self.bed[k]);
            if cut > 0.0 {
                let a = self.cell * self.cell;
                let s = self.take(k, cut);
                for q in 0..LAYERS {
                    got.kg[q] += s.kg[q] * a;
                }
                self.dug[k] = true;
                // fresh-cut faces show the moisture held deeper down
                self.wet[k].local = (self.wet[k].local + 0.25).min(0.4);
            }
            self.refresh(k);
        }
        got
    }

    /// Lay `spoil` (kg by horizon) down as a loose heap of radius `r` at (x, z), then let it
    /// slump to what its moisture lets it stand at.
    pub fn spill(&mut self, x: f32, z: f32, r: f32, spoil: &Spoil) {
        let cells = self.disc(x, z, r);
        if cells.is_empty() {
            return;
        }
        let w: Vec<f32> = cells
            .iter()
            .map(|&(_, d)| 1.0 - (d / r).powi(2) + 0.02)
            .collect();
        let sum: f32 = w.iter().sum();
        let a = self.cell * self.cell;
        for (c, &(k, _)) in cells.iter().enumerate() {
            for q in 0..LAYERS {
                self.turned[k].kg[q] += spoil.kg[q] * w[c] / sum / a;
            }
            self.refresh(k);
        }
        // the heap spreads until every flank stands at what it can hold.
        // Active-front queue over a 1-cell sentinel-padded bounding box eliminates 2,000
        // full-disc scans, 4,000 Vec allocations, per-pop div/rem, and per-neighbor bounds checks.
        let reach = (r * 2.5).max((spoil.volume() * 6.0).cbrt() * 1.6);
        let reach_sq = reach * reach;
        let n = self.n;
        let n_i64 = n as i64;
        let ci = ((x - self.origin.0) / self.cell) as i64;
        let cj = ((z - self.origin.1) / self.cell) as i64;
        let span = ((reach / self.cell).ceil() as i64).saturating_add(2);
        let x0 = ci.saturating_sub(span).max(0) as usize;
        let x1 = ci.saturating_add(span).min(n_i64 - 1) as usize;
        let z0 = cj.saturating_sub(span).max(0) as usize;
        let z1 = cj.saturating_add(span).min(n_i64 - 1) as usize;
        // 1-cell sentinel ring makes every 8-neighbor offset unconditionally in bounds.
        let bw = (x1 - x0 + 1) + 2;
        let bh = (z1 - z0 + 1) + 2;
        let bsz = bw * bh;
        #[derive(Clone, Copy)]
        struct SpillCell {
            top: f32,
            base_top: f32,
            stone: f32,
            lim: f32,
            td: f32,
            inv_pack: f32,
            kg: [f32; LAYERS],
            flags: u8, // bit 0 = in_reach, bit 1 = in_queue, bit 2 = touched, bit 3 = valid
        }
        const IN_REACH: u8 = 1;
        const IN_QUEUE: u8 = 2;
        const TOUCHED: u8 = 4;
        const VALID: u8 = 8;
        let mut grid = vec![
            SpillCell {
                top: f32::MAX,
                base_top: 0.0,
                stone: f32::MIN,
                lim: f32::MAX,
                td: 0.0,
                inv_pack: 1.0,
                kg: [0.0; LAYERS],
                flags: 0,
            };
            bsz
        ];
        for j in z0..=z1 {
            let cz = self.origin.1 + (j as f32 + 0.5) * self.cell;
            let dz = cz - z;
            let dz2 = dz * dz;
            let row = j * n;
            let brow = (j - z0 + 1) * bw;
            for i in x0..=x1 {
                let k = row + i;
                let cx = self.origin.0 + (i as f32 + 0.5) * self.cell;
                let dx = cx - x;
                let mut flags = VALID;
                if dx * dx + dz2 < reach_sq {
                    flags |= IN_REACH;
                }
                grid[brow + (i - x0 + 1)] = SpillCell {
                    top: self.top[k],
                    base_top: self.in_place_top(k),
                    stone: self.stone[k],
                    lim: self.repose(k)
                        * self.cell
                        * (0.85 + 0.3 * foreplay_lattice::util::h2(i as i32, j as i32)),
                    td: self.turned_depth(k),
                    inv_pack: 1.0 - self.packed[k],
                    kg: self.turned[k].kg,
                    flags,
                };
            }
        }
        let mut curr: Vec<usize> = Vec::with_capacity(cells.len() * 4);
        let mut next: Vec<usize> = Vec::with_capacity(cells.len() * 4);
        for &(k, _) in &cells {
            let (i, j) = (k % n, k / n);
            let bi = (j - z0 + 1) * bw + (i - x0 + 1);
            if grid[bi].flags & IN_QUEUE == 0 {
                grid[bi].flags |= IN_QUEUE;
                curr.push(bi);
            }
        }
        let inv_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;
        let bw_i = bw as isize;
        let nbs: [(isize, bool); 8] = [
            (1, false),
            (-1, false),
            (bw_i, false),
            (-bw_i, false),
            (bw_i + 1, true),
            (bw_i - 1, true),
            (-bw_i + 1, true),
            (-bw_i - 1, true),
        ];
        for _ in 0..2000 {
            if curr.is_empty() {
                break;
            }
            let flip = self.rng.u() & 1 == 1;
            let mut moved = false;
            let len = curr.len();
            for idx in 0..len {
                let bk = curr[if flip { len - 1 - idx } else { idx }];
                grid[bk].flags &= !IN_QUEUE;
                let tv = grid[bk].td;
                if tv <= 1e-5 {
                    continue;
                }
                let lim = grid[bk].lim;
                let top_k = grid[bk].top;
                let mut drops = [(0usize, 0.0f32); 8];
                let mut sum = 0.0f32;
                let mut cnt = 0usize;
                for &(off, diag) in &nbs {
                    let bm = (bk as isize + off) as usize;
                    let cm = &grid[bm];
                    if cm.flags & VALID == 0 {
                        continue;
                    }
                    let over = if diag {
                        (top_k - cm.top) * inv_sqrt2 - lim
                    } else {
                        top_k - cm.top - lim
                    };
                    if over > 0.0 {
                        drops[cnt] = (bm, over);
                        sum += over;
                        cnt += 1;
                    }
                }
                if cnt == 0 {
                    continue;
                }
                let mv = (0.5 * sum / (cnt as f32 + 1.0)).min(tv);
                if mv < 2e-5 {
                    continue;
                }
                moved = true;
                let frac = mv / tv;
                let inv_sum = 1.0 / sum;
                let mut part = [0.0f32; LAYERS];
                let new_td_k = {
                    let ck = &mut grid[bk];
                    let mut vol = 0.0f32;
                    for q in 0..LAYERS {
                        let p = ck.kg[q] * frac;
                        part[q] = p;
                        ck.kg[q] -= p;
                        vol += ck.kg[q] * INV_TURNED_RHO[q];
                    }
                    let td = vol * ck.inv_pack;
                    ck.td = td;
                    ck.top = (ck.base_top + td).max(ck.stone);
                    ck.flags |= TOUCHED;
                    td
                };
                let new_top_k = grid[bk].top;
                for &(bm, over) in drops.iter().take(cnt) {
                    let f = over * inv_sum;
                    let cm = &mut grid[bm];
                    let mut vol = 0.0f32;
                    for q in 0..LAYERS {
                        cm.kg[q] += part[q] * f;
                        vol += cm.kg[q] * INV_TURNED_RHO[q];
                    }
                    let td = vol * cm.inv_pack;
                    cm.td = td;
                    cm.top = (cm.base_top + td).max(cm.stone);
                    cm.flags |= TOUCHED;
                    if cm.flags & IN_REACH != 0 && cm.flags & IN_QUEUE == 0 && td > 1e-5 {
                        cm.flags |= IN_QUEUE;
                        next.push(bm);
                    }
                }
                if grid[bk].flags & IN_REACH != 0
                    && grid[bk].flags & IN_QUEUE == 0
                    && new_td_k > 1e-5
                {
                    grid[bk].flags |= IN_QUEUE;
                    next.push(bk);
                }
                for &(off, diag) in &nbs {
                    let bm = (bk as isize + off) as usize;
                    let cm = &mut grid[bm];
                    if cm.flags & IN_REACH != 0 && cm.flags & IN_QUEUE == 0 && cm.td > 1e-5 {
                        let drop = if diag {
                            (cm.top - new_top_k) * inv_sqrt2
                        } else {
                            cm.top - new_top_k
                        };
                        if drop > cm.lim {
                            cm.flags |= IN_QUEUE;
                            next.push(bm);
                        }
                    }
                }
            }
            curr.clear();
            std::mem::swap(&mut curr, &mut next);
            if !moved {
                break;
            }
        }
        // Write back only touched cells in the padded bounding box.
        for j in z0..=z1 {
            let row = j * n;
            let brow = (j - z0 + 1) * bw;
            for i in x0..=x1 {
                let c = grid[brow + (i - x0 + 1)];
                if c.flags & TOUCHED != 0 {
                    let k = row + i;
                    self.turned[k].kg = c.kg;
                    self.top[k] = c.top;
                }
            }
        }
    }

    /// How steep turned soil stands (rise over run) at its wetness: dry crumbs run at about 35
    /// degrees, damp clods hold 50 or more, saturated soil slumps to mud.
    pub fn repose(&self, k: usize) -> f32 {
        let s = self.wet[k].surface(0.0);
        let c = Horizon::Topsoil.stuff().cohesion;
        let damp = smooth(0.05, 0.35, s) * c;
        let drown = smooth(0.85, 1.0, s);
        lerp(lerp(0.65, 0.85, damp), 0.35, drown)
    }

    /// Lets column `k` shed turned soil if it stands too steep. Returns whether any moved.
    #[cfg(feature = "iguazu")]
    pub(crate) fn ease(&mut self, k: usize) -> bool {
        let n = self.n as i64;
        let tv = self.turned_depth(k);
        if tv <= 1e-5 {
            return false;
        }
        let (i, j) = ((k % self.n) as i64, (k / self.n) as i64);
        let lim = self.repose(k)
            * self.cell
            * (0.85 + 0.3 * foreplay_lattice::util::h2(i as i32, j as i32));
        let mut drops = [(0usize, 0.0f32); 8];
        let mut sum = 0.0;
        let mut cnt = 0;
        for (di, dj) in [
            (1, 0),
            (-1, 0),
            (0, 1),
            (0, -1),
            (1, 1),
            (1, -1),
            (-1, 1),
            (-1, -1),
        ] {
            let (a, b) = (i + di, j + dj);
            if a < 0 || b < 0 || a >= n || b >= n {
                continue;
            }
            let m = (b * n + a) as usize;
            let run = if di != 0 && dj != 0 {
                std::f32::consts::SQRT_2
            } else {
                1.0
            };
            let over = (self.top[k] - self.top[m] - lim * run) / run;
            if over > 0.0 {
                drops[cnt] = (m, over);
                sum += over;
                cnt += 1;
            }
        }
        if cnt == 0 {
            return false;
        }
        // move half the excess, at most what the heap holds here; stop once it is a hair
        let mv = (0.5 * sum / (cnt as f32 + 1.0)).min(tv);
        if mv < 2e-5 {
            return false;
        }
        let frac = mv / tv;
        let mut part = Spoil::default();
        for q in 0..LAYERS {
            part.kg[q] = self.turned[k].kg[q] * frac;
            self.turned[k].kg[q] -= part.kg[q];
        }
        for &(m, over) in drops.iter().take(cnt) {
            let f = over / sum;
            for q in 0..LAYERS {
                self.turned[m].kg[q] += part.kg[q] * f;
            }
            self.refresh(m);
        }
        self.refresh(k);
        true
    }

    /// Drops `spoil` (kg by horizon) on column `k` as it is; [`Soil::ease`] levels it out.
    #[cfg(feature = "iguazu")]
    pub(crate) fn drop_on(&mut self, k: usize, spoil: &Spoil) {
        let a = self.cell * self.cell;
        for q in 0..LAYERS {
            self.turned[k].kg[q] += spoil.kg[q] / a;
        }
        self.refresh(k);
    }

    /// A foot (or a hand, a knee, a tyre) pressing an ellipse at (x, z) with half axes `ax`
    /// along `heading` and `az` across it, at `kpa` (80 kPa is a walking 70 kg adult). Moss and
    /// litter crush, humus gives a little, mineral soil barely; the crushed mat squeezes its
    /// water out into the print. Returns the deepest sink (m).
    pub fn press(&mut self, x: f32, z: f32, ax: f32, az: f32, heading: f32, kpa: f32) -> f32 {
        self.apply_contact(&foreplay_ground::GroundContact::foot([x, z], heading, [ax, az], kpa))
    }

    /// Applies a shared [`foreplay_ground::GroundContact`] event (foot, paw or tyre) to this soil
    /// and returns the deepest sink (m).
    pub fn apply_contact(&mut self, contact: &foreplay_ground::GroundContact) -> f32 {
        let [x, z] = contact.at;
        let [ax, az] = contact.half;
        let reach = contact.reach();
        if !(reach > 0.0
            && self.n > 0
            && self.cell.is_finite()
            && self.cell > 0.0
            && self.origin.0.is_finite()
            && self.origin.1.is_finite())
        {
            return 0.0;
        }
        let n_i64 = self.n as i64;
        let lo_i = (((x - reach - self.origin.0) / self.cell).floor().max(0.0) as i64)
            .saturating_sub(1)
            .max(0);
        let hi_i = (((x + reach - self.origin.0) / self.cell).ceil() as i64)
            .saturating_add(1)
            .min(n_i64 - 1);
        let lo_j = (((z - reach - self.origin.1) / self.cell).floor().max(0.0) as i64)
            .saturating_sub(1)
            .max(0);
        let hi_j = (((z + reach - self.origin.1) / self.cell).ceil() as i64)
            .saturating_add(1)
            .min(n_i64 - 1);
        if lo_i > hi_i || lo_j > hi_j {
            return 0.0;
        }
        let (s, c) = contact.heading.sin_cos();
        let load = (contact.kpa / 80.0).max(0.0);
        let speed = if contact.slip[0].is_finite() && contact.slip[1].is_finite() {
            let v = contact.slip[0].hypot(contact.slip[1]);
            if v.is_finite() { v } else { 0.0 }
        } else {
            0.0
        };
        let skid = speed / (speed + 2.0);
        let slip_compaction = 1.0 + 0.5 * skid;
        let has_lug = matches!(
            contact.kind,
            foreplay_ground::ContactKind::Foot | foreplay_ground::ContactKind::Tyre
        );
        let r2 = reach * reach;
        let mut deepest: f32 = 0.0;
        for j in lo_j..=hi_j {
            for i in lo_i..=hi_i {
                let (i_u, j_u) = (i as usize, j as usize);
                let (cx, cz) = self.centre(i_u, j_u);
                let (dx, dz) = (cx - x, cz - z);
                if r2.is_finite() && dx * dx + dz * dz > r2 {
                    continue;
                }
                let base = contact.weight_at(cx, cz);
                if !(base > 0.0) {
                    continue;
                }
                let shape = if has_lug {
                    let (u, v) = ((dx * c + dz * s) / ax, (-dx * s + dz * c) / az);
                    let lug = if (u * 7.0 + 0.5 * v).rem_euclid(1.0) < 0.45 {
                        1.0
                    } else {
                        0.9
                    };
                    base * lug
                } else {
                    base
                };
                let k = self.idx(i_u, j_u);
                let before = self.in_place_top(k) + self.turned_depth(k);
                let mut squeeze = 0.0;
                for h in ALL {
                    let q = h.index();
                    let st = h.stuff();
                    let nat = natural(h, self.kg[k][q]);
                    let floor = nat * (1.0 - st.crush);
                    let target = lerp(
                        nat,
                        floor,
                        clamp(
                            0.8 * libm::powf(load, 0.6) * shape * slip_compaction,
                            0.0,
                            1.0,
                        ),
                    );
                    if self.t[k][q] > target {
                        // crushed moss gives up the water it held
                        if h == Horizon::Moss {
                            let m = crate::horizon::wetness(h);
                            squeeze +=
                                (self.t[k][q] - target) / nat.max(1e-6) * self.wet[k].sat * m.pore_m;
                        }
                        self.t[k][q] = target;
                    }
                }
                // turned soil packs down by up to a fifth
                if self.turned[k].total() > 0.0 {
                    let f = 0.2 * shape * clamp(load * slip_compaction, 0.0, 1.0);
                    self.packed[k] = self.packed[k].max(f);
                }
                if squeeze > 0.0 {
                    let m = crate::horizon::wetness(Horizon::Moss);
                    let ds = squeeze / m.pore_m;
                    self.wet[k].sat = (self.wet[k].sat - ds).max(0.0);
                    self.wet[k].film += squeeze;
                    self.wet[k].local -= (0.15 + 0.1 * skid) * shape;
                }
                if !self.dug[k] {
                    self.set_bands(k);
                }
                self.refresh(k);
                let after = self.in_place_top(k) + self.turned_depth(k);
                deepest = deepest.max(before - after);
            }
        }
        deepest
    }

    /// How fast water soaks down through the surface (m/s), saturated hydraulic conductivity of
    /// what lies there. Forest humus over loam takes 100 mm/h and more, so rain rarely stands on
    /// it; a trodden path or a print is compacted and takes far less; the clay-rich subsoil at
    /// the bottom of a pit takes a few mm/h, so pits fill.
    pub fn ksat(&self, k: usize) -> f32 {
        if self.turned[k].total() > 0.05 {
            return 4.0e-5 * (1.0 - 3.0 * self.packed[k]);
        }
        for h in ALL {
            let q = h.index();
            if self.t[k][q] < 0.002 {
                continue;
            }
            let nat = natural(h, self.kg[k][q]).max(1e-6);
            let dense = clamp(self.t[k][q] / nat, 0.0, 1.0);
            let base = match h {
                Horizon::Moss | Horizon::Litter => continue,
                Horizon::Humus => 3.0e-5,
                Horizon::Topsoil => 1.2e-5,
                Horizon::Subsoil => 8.0e-7,
            };
            return base * dense.powi(8);
        }
        8.0e-7
    }
    /// Water the soil under the surface can take before it is full (m): about half the pore
    /// space of the humus and topsoil left in the column.
    pub fn store(&self, k: usize) -> f32 {
        0.5 * (0.6 * self.t[k][2] + 0.45 * self.t[k][3] + 0.1 * self.t[k][4]).max(0.002)
    }

    /// `kg` of water that comes down at (x, z) in some other way than as rain, such as from melting snow.
    /// It lies there until [`Soil::step`] lets it soak in or run off. False when that is not on this soil.
    pub fn pour(&mut self, x: f32, z: f32, kg: f32) -> bool {
        let Some((i, j)) = self.at(x, z) else { return false };
        let k = self.idx(i, j);
        // a kilogram over a square metre is a millimetre
        self.pond[k] += kg * 1e-3 / (self.cell * self.cell);
        true
    }

    /// Advance `dt` seconds under `rain_mm_h` of rain: each surface soaks and dries by its own
    /// horizon's wetness preset, crushed moss springs back, and film above what a surface holds
    /// runs to every lower neighbour and pools in prints and pits.
    pub fn step(&mut self, dt: f32, rain_mm_h: f32) {
        let n = self.n;
        let nn = n * n;
        let rain = foreplay_wetness::rain_m_per_s(rain_mm_h) * dt;
        let q_moss = Horizon::Moss.index();
        let moss_stuff = Horizon::Moss.stuff();
        let moss_goal_factor = 1.0 - (1.0 - moss_stuff.spring) * moss_stuff.crush;
        let spring_k = (dt / 90.0).min(1.0);
        let mut active_runoff: Vec<(usize, f32)> = Vec::new();
        for k in 0..nn {
            let h = self.surface_horizon(k);
            let m = crate::horizon::wetness(h);
            // pond water feeds the film it lies on
            let w = rain + self.pond[k];
            self.pond[k] = 0.0;
            self.wet[k].step(&m, w, false, dt);
            // what the surface does not hold soaks on down at the soil's own rate
            let room = (self.store(k) - self.deep[k]).max(0.0);
            let inf = (self.ksat(k) * dt).min(self.wet[k].film).min(room);
            self.wet[k].film -= inf;
            self.deep[k] += inf;
            // moss springs back toward its natural loft, quickly at first
            let nat = natural(Horizon::Moss, self.kg[k][q_moss]);
            if self.t[k][q_moss] < nat {
                let goal = nat * moss_goal_factor;
                if self.t[k][q_moss] < goal {
                    self.t[k][q_moss] += (goal - self.t[k][q_moss]) * spring_k;
                    self.refresh(k);
                }
            }
            let free = self.wet[k].runoff(&m);
            if free > 0.0 {
                active_runoff.push((k, free));
            }
        }
        // runoff: film above the hold goes to every lower neighbour, shared by drop, never past
        // level; the sweep direction alternates. Skip buffer allocation when nothing runs off.
        let flip = self.rng.u() & 1 == 1;
        if active_runoff.is_empty() {
            return;
        }
        let mut out = vec![0.0f32; nn];
        let n_i64 = n as i64;
        let len = active_runoff.len();
        for idx in 0..len {
            let (k, free) = active_runoff[if flip { len - 1 - idx } else { idx }];
            let (i, j) = (k % n, k / n);
            let lvl = self.top[k] + self.wet[k].film;
            let mut drops = [(0usize, 0.0f32); 4];
            let (mut cnt, mut sum) = (0, 0.0);
            for (di, dj) in [(1i64, 0i64), (-1, 0), (0, 1), (0, -1)] {
                let (a, b) = (i as i64 + di, j as i64 + dj);
                if a < 0 || b < 0 || a >= n_i64 || b >= n_i64 {
                    continue;
                }
                let o = b as usize * n + a as usize;
                let d = lvl - (self.top[o] + self.wet[o].film + out[o]);
                if d > 0.0 {
                    drops[cnt] = (o, d);
                    sum += d;
                    cnt += 1;
                }
            }
            if cnt == 0 {
                continue;
            }
            // never past level: at most half the largest drop
            let mv = free.min(0.5 * sum / cnt as f32);
            self.wet[k].film -= mv;
            for &(o, d) in drops.iter().take(cnt) {
                out[o] += mv * d / sum;
            }
        }
        for (p, o) in self.pond.iter_mut().zip(&out) {
            *p += o;
        }
    }

    /// Sum of water moved this way and that, for a quick look at puddles (m of water, max).
    pub fn deepest_film(&self) -> f32 {
        self.wet
            .iter()
            .zip(&self.pond)
            .map(|(w, p)| w.film + p)
            .fold(0.0, f32::max)
    }

    /// The fields the shader reads, one RGBA texel per column, three layers:
    /// 0: top of the soil (stones not included), base of moss, base of litter, base of humus
    ///    (where they were laid down: a pit's walls keep them);
    /// 1: base of topsoil, parent rock, top of the soil in place (turned soil lies above it),
    ///    organic share of the turned soil;
    /// 2: pore saturation, surface film + puddle (m), stone top (or -1e6), moss loft (present
    ///    over natural thickness: 1 untouched, lower where crushed).
    pub fn texels(&self) -> Vec<[f32; 4]> {
        let nn = self.n * self.n;
        let mut out = vec![[0.0f32; 4]; nn * 3];
        for k in 0..nn {
            let [b0, b1, b2, b3] = self.bands[k];
            let it = self.in_place_top(k);
            let soil_top = it + self.turned_depth(k);
            out[k] = [soil_top, b0, b1, b2];
            out[nn + k] = [b3, self.bed[k], it, self.turned[k].organic()];
            let nat = natural(Horizon::Moss, self.kg[k][0]);
            let loft = if nat > 1e-5 {
                clamp(self.t[k][0] / nat, 0.0, 1.0)
            } else {
                1.0
            };
            let st = if self.stone[k] > f32::MIN {
                self.stone[k]
            } else {
                -1.0e6
            };
            out[2 * nn + k] = [
                self.wet[k].surface(0.0),
                self.wet[k].film + self.pond[k],
                st,
                loft,
            ];
        }
        out
    }

    /// The stones for the shader, two texels each: (x, y, z, r), (flat, 0, 0, 0).
    pub fn stone_texels(&self) -> Vec<[f32; 4]> {
        let mut out = Vec::with_capacity(self.stones.len() * 2 + 2);
        for st in &self.stones {
            out.push([st.x, st.y, st.z, st.r]);
            out.push([st.flat, 0.0, 0.0, 0.0]);
        }
        if out.is_empty() {
            out.push([0.0, -1.0e6, 0.0, 0.0]);
            out.push([0.0; 4]);
        }
        out
    }
}

fn s_at(x: f32, z: f32, origin: (f32, f32), cell: f32, n: usize) -> Option<(usize, usize)> {
    let fi = (x - origin.0) / cell;
    let fj = (z - origin.1) / cell;
    if fi < 0.0 || fj < 0.0 || fi as usize >= n || fj as usize >= n {
        return None;
    }
    Some((fi as usize, fj as usize))
}

fn h_frac(x: f32, z: f32) -> f32 {
    foreplay_lattice::util::h2((x * 1000.0) as i32, (z * 1000.0) as i32)
}
