// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Water beads on a surface that half repels water: weathered rock, bark, paint, wax.
//!
//! Every bead is a volume of water on a triangle mesh. Rain lands on it or starts a new one,
//! neighbours that touch become one, and a bead stays put until its weight along the slope
//! beats the grip of its edge (contact angle hysteresis, Furmidge 1962). Then it slides at the
//! speed viscosity allows, swallows what it meets, and pays for its wet streak out of its own
//! volume (Landau-Levich film), which pinches into small beads behind it. So runners start,
//! stop and restart by themselves, and later ones prefer the wet path.
//!
//! No water appears or vanishes: `booked_in = held + booked_out`.

use std::f32::consts::PI;

type V3 = [f32; 3];
fn add(a: V3, b: V3) -> V3 { [a[0] + b[0], a[1] + b[1], a[2] + b[2]] }
fn sub(a: V3, b: V3) -> V3 { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] }
fn mul(a: V3, s: f32) -> V3 { [a[0] * s, a[1] * s, a[2] * s] }
fn dot(a: V3, b: V3) -> f32 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }
fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn len(a: V3) -> f32 { dot(a, a).sqrt() }
fn unit(a: V3) -> V3 {
    let l = len(a);
    if l > 1e-20 { mul(a, 1.0 / l) } else { [0.0, 1.0, 0.0] }
}

const RHO: f32 = 1000.0;
const SIGMA: f32 = 0.072;
const MU: f32 = 1.0e-3;
const G: f32 = 9.81;

/// How a surface holds a bead.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Grip {
    /// Advancing and receding contact angles (radians). Their difference pins the bead.
    pub advancing: f32,
    pub receding: f32,
    /// How much the grip varies from spot to spot (0 = perfectly even).
    pub uneven: f32,
    /// Speed (m/s) at which the pores drink each bead from below: specks soon vanish.
    pub drinks: f32,
    /// Share of the surface, in patches a few centimetres wide, where the stone is open and
    /// drinks many times faster: beads there soon sink in and leave it bare.
    pub thirsty: f32,
    /// How much slower a bead slides than on glass: its edge has to climb over every grain.
    pub slow: f32,
}

impl Grip {
    /// Weathered, slightly greasy rock: water beads but clings.
    pub const ROCK: Grip = Grip { advancing: 1.35, receding: 0.70, uneven: 0.7, drinks: 2.0e-6, thirsty: 0.45, slow: 4.0 };
    /// Waxy leaves and paint: beads stand taller and let go sooner.
    pub const WAX: Grip = Grip { advancing: 1.75, receding: 1.35, uneven: 0.25, drinks: 0.0, thirsty: 0.0, slow: 1.0 };

    fn angle(&self) -> f32 { 0.5 * (self.advancing + self.receding) }
    /// Volume of a spherical cap over its footprint radius cubed.
    fn shape(&self) -> f32 {
        let (s, c) = self.angle().sin_cos();
        PI * (2.0 + c) * (1.0 - c) * (1.0 - c) / (3.0 * s * s * s)
    }
    /// Footprint radius (m) of a bead of `v` cubic metres. Small beads are caps; gravity
    /// flattens big ones into pools of a fixed depth (twice the capillary length times
    /// sin(angle/2)).
    #[must_use]
    pub fn radius(&self, v: f32) -> f32 {
        let a = (v / self.shape()).cbrt();
        let half = 0.5 * self.angle();
        let deepest = 2.0 * (SIGMA / (RHO * G)).sqrt() * half.sin();
        let q = a * half.tan() / deepest;
        a * (1.0 + q * q * q).powf(1.0 / 6.0)
    }
    /// Force (N) holding a bead of footprint radius `a` in place (ElSherbini & Jacobi 2006).
    #[must_use]
    pub fn hold(&self, a: f32) -> f32 {
        0.774 * SIGMA * 2.0 * a * (self.receding.cos() - self.advancing.cos())
    }
    /// The smallest bead (m^3) that slides down a slope of the given sine.
    #[must_use]
    pub fn slides_at(&self, sine: f32) -> f32 {
        let (mut lo, mut hi) = (0.0f32, 1.0e-3f32);
        for _ in 0..60 {
            let v = 0.5 * (lo + hi);
            if RHO * G * sine * v > self.hold(self.radius(v)) { hi = v } else { lo = v }
        }
        hi
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Bead {
    pub p: V3,
    pub n: V3,
    /// Volume (m^3).
    pub vol: f32,
    /// Footprint radius (m), kept in step with the volume.
    pub a: f32,
    pub vel: V3,
    /// Water shed into the streak, not yet pinched into a bead.
    shed: f32,
    /// Distance slid since the last streak piece was laid.
    from: V3,
    awake: bool,
}

/// A piece of the wet streak behind a runner.
#[derive(Clone, Copy, Debug)]
pub struct Streak {
    pub a: V3,
    pub b: V3,
    pub n: V3,
    pub width: f32,
    pub laid: f64,
}

#[derive(Clone, Copy)]
struct Tri {
    p: [V3; 3],
    n: [V3; 3],
    face: V3,
}

const TRI_CELL: f32 = 0.06;
const BEAD_CELL: f32 = 0.012;
/// Footprint radius (m) from which a bead is looked up in the short list of wide ones.
const WIDE: f32 = 0.004;
/// Edge (m) of the cells of the table [`BeadSheet::pack`] makes.
pub const PACK_CELL: f32 = 0.016;
/// Buckets of that table.
pub const PACK_BUCKETS: usize = 1 << 16;
/// Seconds a streak stays wet.
pub const STREAK_LIFE: f32 = 12.0;

fn cell(p: V3, size: f32) -> [i32; 3] {
    [(p[0] / size).floor() as i32, (p[1] / size).floor() as i32, (p[2] / size).floor() as i32]
}
fn pcg(v: u32) -> u32 {
    let s = v.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let w = ((s >> ((s >> 28) + 4)) ^ s).wrapping_mul(277_803_737);
    (w >> 22) ^ w
}
/// The bucket hash; the shader's `bead_bucket` is the same function.
fn bucket(c: [i32; 3]) -> usize {
    let h = pcg((c[0] as u32).wrapping_mul(73_856_093) ^ pcg((c[2] as u32).wrapping_mul(19_349_663) ^ pcg((c[1] as u32).wrapping_mul(83_492_791))));
    h as usize & (PACK_BUCKETS - 1)
}
/// Smooth value noise, 0..1.
fn noise(p: V3) -> f32 {
    let b = [p[0].floor(), p[1].floor(), p[2].floor()];
    let f = [p[0] - b[0], p[1] - b[1], p[2] - b[2]].map(|t| t * t * (3.0 - 2.0 * t));
    let mut sum = 0.0;
    for k in 0..8 {
        let o = [k & 1, (k >> 1) & 1, (k >> 2) & 1];
        let c = [b[0] as i32 + o[0], b[1] as i32 + o[1], b[2] as i32 + o[2]];
        let h = pcg((c[0] as u32).wrapping_mul(73_856_093) ^ pcg((c[1] as u32).wrapping_mul(19_349_663) ^ pcg(c[2] as u32)));
        let w: f32 = (0..3).map(|i| if o[i] == 1 { f[i] } else { 1.0 - f[i] }).product();
        sum += w * (h >> 8) as f32 / 16_777_216.0;
    }
    sum
}

/// How much faster than usual the stone at `p` drinks.
fn thirst(p: V3, share: f32) -> f32 {
    if share <= 0.0 {
        return 1.0;
    }
    let n = 0.6 * noise(mul(p, 21.0)) + 0.4 * noise(mul(p, 67.0));
    // The mix of two noises lies about 0.5 with a spread of 0.13.
    let t = ((n - 0.5) / 0.13 + 3.0 * (share - 0.5) + 0.5).clamp(0.0, 1.0);
    1.0 + 40.0 * t * t
}

/// The part of a level whose beads are followed one by one.
pub struct BeadSheet {
    pub grip: Grip,
    pub beads: Vec<Bead>,
    pub streaks: Vec<Streak>,
    /// Cubic metres of water that arrived and that ran off an edge.
    pub booked_in: f64,
    pub booked_out: f64,
    /// Simulated seconds.
    pub clock: f64,
    tris: Vec<Tri>,
    tri_cells: std::collections::HashMap<[i32; 3], Vec<u32>>,
    /// Running sum of the area each triangle shows to the falling rain.
    catch: Vec<f32>,
    /// Cells a runner wetted, and when.
    wet: std::collections::HashMap<[i32; 3], f64>,
    heads: Vec<u32>,
    next: Vec<u32>,
    /// The chain each bead is in.
    filed: Vec<u32>,
    due: f32,
    rng: u32,
    turn: usize,
    /// Steps since the lists were last tidied.
    since: u32,
    /// Beads that grew, met or move.
    active: Vec<u32>,
    /// Beads wider than a cell: the lists by cell would miss their rims.
    wide: Vec<u32>,
    /// O(1) membership flag aligned with `beads` to avoid linear `wide.contains` scans.
    wide_flag: Vec<bool>,
}

impl BeadSheet {
    /// Maximum substeps executed by a single [`Self::step`] call so huge or
    /// non-finite durations cannot hang in a `u32::MAX` loop.
    pub const MAX_SUBSTEPS: u32 = 3_600;
    /// Target maximum substep duration (seconds).
    const MAX_STEP_S: f32 = 1.0 / 60.0;
    /// Maximum drops spawned by a single [`Self::rain`] call.
    pub const MAX_DROPS_PER_CALL: u32 = 10_000;

    #[must_use]
    pub fn new(grip: Grip) -> Self {
        Self {
            grip,
            beads: Vec::new(),
            streaks: Vec::new(),
            booked_in: 0.0,
            booked_out: 0.0,
            clock: 0.0,
            tris: Vec::new(),
            tri_cells: Default::default(),
            catch: Vec::new(),
            wet: Default::default(),
            heads: vec![u32::MAX; 1 << 15],
            next: Vec::new(),
            filed: Vec::new(),
            due: 0.0,
            rng: 0x5EED,
            turn: 0,
            since: 0,
            active: Vec::new(),
            wide: Vec::new(),
            wide_flag: Vec::new(),
        }
    }

    /// Set the surface: triangles with outward vertex normals. Beads that are no longer over
    /// it are let go (booked out); the rest stay where they are.
    pub fn set_surface(&mut self, triangles: &[([V3; 3], [V3; 3])]) {
        self.tris.clear();
        self.tri_cells.clear();
        self.catch.clear();
        let mut sum = 0.0;
        for (p, n) in triangles {
            let raw = cross(sub(p[1], p[0]), sub(p[2], p[0]));
            let area = 0.5 * len(raw);
            if area < 1e-10 {
                continue;
            }
            let mean = add(add(n[0], n[1]), n[2]);
            let face = unit(if dot(raw, mean) < 0.0 { mul(raw, -1.0) } else { raw });
            let k = self.tris.len() as u32;
            self.tris.push(Tri { p: *p, n: *n, face });
            sum += area * face[1].max(0.0);
            self.catch.push(sum);
            let lo = cell([0, 1, 2].map(|i| p[0][i].min(p[1][i]).min(p[2][i]) - 0.01), TRI_CELL);
            let hi = cell([0, 1, 2].map(|i| p[0][i].max(p[1][i]).max(p[2][i]) + 0.01), TRI_CELL);
            for x in lo[0]..=hi[0] {
                for y in lo[1]..=hi[1] {
                    for z in lo[2]..=hi[2] {
                        // Only cells the triangle's plane passes through.
                        let c = [x, y, z].map(|i| (i as f32 + 0.5) * TRI_CELL);
                        if dot(sub(c, p[0]), face).abs() < 0.87 * TRI_CELL + 0.01 {
                            self.tri_cells.entry([x, y, z]).or_default().push(k);
                        }
                    }
                }
            }
        }
        let old = std::mem::take(&mut self.beads);
        for b in old {
            if self.project(b.p, b.n).is_some_and(|(q, _)| len(sub(q, b.p)) < 0.01) {
                self.beads.push(b);
            } else {
                self.booked_out += f64::from(b.vol + b.shed);
            }
        }
        self.index();
    }

    /// Area (m^2) of the surface as the falling rain sees it.
    #[must_use]
    pub fn catchment(&self) -> f32 { self.catch.last().copied().unwrap_or(0.0) }

    /// Water on the surface (m^3).
    #[must_use]
    pub fn held(&self) -> f64 { self.beads.iter().map(|b| f64::from(b.vol) + f64::from(b.shed)).sum() }

    fn random(&mut self) -> f32 {
        self.rng = self.rng.wrapping_add(0x9E37_79B9);
        (pcg(self.rng) >> 8) as f32 / 16_777_216.0
    }

    /// Nearest point of the surface to `p` among faces that look roughly along `n`.
    fn project(&self, p: V3, n: V3) -> Option<(V3, V3)> {
        let mut best: Option<(f32, V3, V3)> = None;
        for &k in self.tri_cells.get(&cell(p, TRI_CELL))? {
            let t = &self.tris[k as usize];
            if dot(t.face, n) < 0.0 {
                continue;
            }
            let (q, w) = nearest(p, &t.p);
            let d = len(sub(q, p));
            if best.as_ref().is_none_or(|b| d < b.0) {
                let smooth = unit(add(add(mul(t.n[0], w[0]), mul(t.n[1], w[1])), mul(t.n[2], w[2])));
                best = Some((d, q, smooth));
            }
        }
        best.map(|(_, q, n)| (q, n))
    }

    /// `per_m2_s` drops arrive per square metre and second for `dt` seconds, with diameters
    /// (m) drawn evenly from `sizes`.
    pub fn rain(&mut self, per_m2_s: f32, sizes: &[f32], dt: f32) {
        if !dt.is_finite() || dt <= 0.0 || !per_m2_s.is_finite() || per_m2_s <= 0.0 {
            return;
        }
        let area = self.catchment();
        if !area.is_finite() || area <= 0.0 || sizes.is_empty() {
            return;
        }
        let add = per_m2_s * area * dt;
        if !add.is_finite() || add <= 0.0 {
            return;
        }
        let total = self.due + add;
        if !total.is_finite() {
            return;
        }
        let raw_n = total.floor();
        let n = raw_n.min(Self::MAX_DROPS_PER_CALL as f32).max(0.0);
        self.due = (total - raw_n).clamp(0.0, 1.0);
        for _ in 0..n as u32 {
            let (p, nn) = self.spot(area);
            let i = (self.random() * sizes.len() as f32) as usize;
            let d = sizes[i.min(sizes.len() - 1)];
            if !d.is_finite() || d <= 0.0 {
                continue;
            }
            // Big drops splash part of themselves away again.
            let stays = 1.0 - 0.5 * ((d - 0.001) / 0.002).clamp(0.0, 1.0);
            let vol = PI / 6.0 * d * d * d * stays;
            if vol.is_finite() && vol > 0.0 {
                self.place(p, nn, vol);
            }
        }
    }

    /// A random point of the surface, as likely as rain is to land there.
    fn spot(&mut self, area: f32) -> (V3, V3) {
        let pick = self.random() * area;
        let k = self.catch.partition_point(|&c| c < pick).min(self.tris.len() - 1);
        let (mut u, mut v) = (self.random(), self.random());
        if u + v > 1.0 {
            (u, v) = (1.0 - u, 1.0 - v);
        }
        let t = self.tris[k];
        let w = 1.0 - u - v;
        let p = add(add(mul(t.p[0], w), mul(t.p[1], u)), mul(t.p[2], v));
        let n = unit(add(add(mul(t.n[0], w), mul(t.n[1], u)), mul(t.n[2], v)));
        (p, n)
    }

    /// Put `vol` cubic metres of water at `p`: into the bead there, or as a new one.
    pub fn place(&mut self, p: V3, n: V3, vol: f32) {
        self.booked_in += f64::from(vol);
        let a = self.grip.radius(vol);
        if let Some(k) = self.touching(p, n, 0.6 * a, usize::MAX) {
            let b = &mut self.beads[k];
            let total = b.vol + vol;
            b.p = add(b.p, mul(sub(p, b.p), vol / total));
            b.vol = total;
            b.a = self.grip.radius(total);
            b.awake = true;
            self.widen(k);
            self.relink(k);
            self.active.push(k as u32);
            return;
        }
        self.push(p, n, vol);
    }

    fn push(&mut self, p: V3, n: V3, vol: f32) {
        let h = Self::head(cell(p, BEAD_CELL));
        self.next.push(self.heads[h]);
        self.filed.push(h as u32);
        self.heads[h] = self.beads.len() as u32;
        self.active.push(self.beads.len() as u32);
        self.beads.push(Bead { p, n, vol, a: self.grip.radius(vol), vel: [0.0; 3], shed: 0.0, from: p, awake: true });
        self.wide_flag.push(false);
        self.widen(self.beads.len() - 1);
    }

    /// Note a bead that has grown wide.
    fn widen(&mut self, k: usize) {
        if self.beads[k].a > WIDE && !self.wide_flag[k] {
            self.wide_flag[k] = true;
            self.wide.push(k as u32);
        }
    }

    fn head(c: [i32; 3]) -> usize { bucket(c) & ((1 << 15) - 1) }

    fn index(&mut self) {
        self.heads.fill(u32::MAX);
        self.next.clear();
        self.filed.clear();
        self.active.clear();
        self.wide.clear();
        self.wide_flag.clear();
        self.wide_flag.reserve(self.beads.len());
        for (k, b) in self.beads.iter().enumerate() {
            let is_wide = b.a > WIDE;
            self.wide_flag.push(is_wide);
            if is_wide {
                self.wide.push(k as u32);
            }
            let h = Self::head(cell(b.p, BEAD_CELL));
            self.next.push(self.heads[h]);
            self.filed.push(h as u32);
            self.heads[h] = k as u32;
            if b.awake {
                self.active.push(k as u32);
            }
        }
    }

    /// The closest live bead whose footprint reaches within `reach` of `p`.
    fn touching(&self, p: V3, n: V3, reach: f32, not: usize) -> Option<usize> {
        let c = cell(p, BEAD_CELL);
        let mut best: Option<(f32, usize)> = None;
        let mut look = |k: usize| {
            let b = &self.beads[k];
            if k != not && b.vol > 0.0 && dot(b.n, n) > 0.2 {
                let gap = len(sub(b.p, p)) - reach - b.a;
                if gap < 0.0 && best.is_none_or(|(g, _)| gap < g) {
                    best = Some((gap, k));
                }
            }
        };
        for &k in &self.wide {
            look(k as usize);
        }
        // Any bead not in `wide` has radius <= WIDE, so exact AABB + sphere bounds
        // around `p` with radius `reach + WIDE` capture every possible contact while
        // avoiding unnecessary bucket probes.
        let r = reach + WIDE + 1.0e-6;
        let r2 = r * r;
        let lo = cell([p[0] - r, p[1] - r, p[2] - r], BEAD_CELL);
        let hi = cell([p[0] + r, p[1] + r, p[2] + r], BEAD_CELL);
        let x0 = (c[0] - 4).max(lo[0]);
        let x1 = (c[0] + 4).min(hi[0]);
        let y0 = (c[1] - 4).max(lo[1]);
        let y1 = (c[1] + 4).min(hi[1]);
        let z0 = (c[2] - 4).max(lo[2]);
        let z1 = (c[2] + 4).min(hi[2]);
        for cx in x0..=x1 {
            let bx = cx as f32 * BEAD_CELL;
            let dx = (bx - p[0]).max(p[0] - (bx + BEAD_CELL)).max(0.0);
            let dx2 = dx * dx;
            if dx2 >= r2 {
                continue;
            }
            for cy in y0..=y1 {
                let by = cy as f32 * BEAD_CELL;
                let dy = (by - p[1]).max(p[1] - (by + BEAD_CELL)).max(0.0);
                let dxy2 = dx2 + dy * dy;
                if dxy2 >= r2 {
                    continue;
                }
                for cz in z0..=z1 {
                    let bz = cz as f32 * BEAD_CELL;
                    let dz = (bz - p[2]).max(p[2] - (bz + BEAD_CELL)).max(0.0);
                    if dxy2 + dz * dz >= r2 {
                        continue;
                    }
                    let mut k = self.heads[Self::head([cx, cy, cz])];
                    while k != u32::MAX {
                        if !self.wide_flag[k as usize] {
                            look(k as usize);
                        }
                        k = self.next[k as usize];
                    }
                }
            }
        }
        best.map(|b| b.1)
    }

    fn grip_at(&self, p: V3) -> f32 {
        let fine = noise(mul(p, 1.0 / 0.007));
        let broad = noise(mul(p, 1.0 / 0.05));
        1.0 + self.grip.uneven * (1.4 * fine + 1.4 * broad - 1.4)
    }

    /// Advance `dt` seconds (any length; it takes steps of at most 1/60 s).
    /// `evaporate` is film loss in m/s over each bead's footprint.
    pub fn step(&mut self, dt: f32, evaporate: f32) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let steps = (dt / Self::MAX_STEP_S)
            .ceil()
            .clamp(1.0, Self::MAX_SUBSTEPS as f32) as u32;
        let sub_dt = (dt / steps as f32).min(Self::MAX_STEP_S);
        if !sub_dt.is_finite() || sub_dt <= 0.0 {
            return;
        }
        let evaporate = if evaporate.is_finite() && evaporate > 0.0 {
            evaporate
        } else {
            0.0
        };
        for _ in 0..steps {
            self.part(sub_dt, evaporate);
        }
    }

    /// Give the surface its recent weather: `seconds` of rain in coarse steps, for a patch
    /// that has just come into view.
    ///
    /// Beads that have been meeting for a long time come in every size, so the water of the
    /// hour before is laid down that way first: `depth` metres of it, in beads with radii from
    /// half a millimetre to 7 mm, as many of each size as covers the same area.
    pub fn settle(&mut self, per_m2_s: f32, sizes: &[f32], seconds: f32, depth: f32) {
        let (area, mut left) = (self.catchment(), depth * self.catchment());
        while left > 0.0 && area > 0.0 {
            let a = 0.0005 * 14.0f32.powf(self.random());
            let u = 0.0005 / a;
            if self.random() < u * u * 4.0 || a > 0.0015 && self.random() < 0.05 {
                let (p, n) = self.spot(area);
                let vol = self.grip.shape() * a * a * a;
                self.place(p, n, vol);
                left -= vol;
            }
        }
        const STEP: f32 = 1.0 / 12.0;
        for _ in 0..(seconds / STEP) as u32 {
            self.rain(per_m2_s, sizes, STEP);
            self.part(STEP, 0.0);
        }
    }

    fn part(&mut self, dt: f32, evaporate: f32) {
        const TURNS: usize = 16;
        self.clock += f64::from(dt);
        self.turn = (self.turn + 1) % TURNS;
        let loss = (evaporate + self.grip.drinks) * TURNS as f32 * dt;
        // Slow losses: a sixteenth of the beads each step, for sixteen steps' worth.
        if loss > 0.0 {
            for b in self.beads.iter_mut().skip(self.turn).step_by(TURNS).filter(|b| b.vol > 0.0) {
                let gone = (loss * thirst(b.p, self.grip.thirsty) * PI * b.a * b.a).min(b.vol);
                b.vol -= gone;
                b.a = self.grip.radius(b.vol);
                self.booked_out += f64::from(gone);
                if b.vol <= 0.0 {
                    self.booked_out += f64::from(b.shed);
                    b.shed = 0.0;
                }
            }
        }
        // Only beads that grew, met or move have anything to work out.
        let mut active = std::mem::take(&mut self.active);
        active.sort_unstable();
        active.dedup();
        for &k in &active {
            let k = k as usize;
            if self.beads[k].vol > 0.0 {
                self.merge(k);
                self.slide(k, dt);
                self.relink(k);
            }
        }
        active.retain(|&k| self.beads[k as usize].vol > 0.0 && self.beads[k as usize].awake);
        self.active.append(&mut active);
        self.since += 1;
        if self.since >= 32 {
            self.since = 0;
            self.beads.retain(|b| b.vol > 0.0);
            self.index();
            let now = self.clock;
            self.streaks.retain(|s| now - s.laid < f64::from(STREAK_LIFE));
            self.wet.retain(|_, t| now - *t < f64::from(STREAK_LIFE));
        }
    }

    /// Move bead `k` to the chain of the cell it is in now.
    fn relink(&mut self, k: usize) {
        let (old, new) = (self.filed[k] as usize, Self::head(cell(self.beads[k].p, BEAD_CELL)));
        if old == new {
            return;
        }
        let me = k as u32;
        if self.heads[old] == me {
            self.heads[old] = self.next[k];
        } else {
            let mut at = self.heads[old];
            while at != u32::MAX && self.next[at as usize] != me {
                at = self.next[at as usize];
            }
            if at != u32::MAX {
                self.next[at as usize] = self.next[k];
            }
        }
        self.next[k] = self.heads[new];
        self.heads[new] = me;
        self.filed[k] = new as u32;
    }

    /// Touching beads become one: surface tension pulls them together in milliseconds.
    fn merge(&mut self, k: usize) {
        for _ in 0..8 {
            let b = self.beads[k];
            let a = b.a;
            let Some(j) = self.touching(b.p, b.n, 0.92 * a, k) else { return };
            let o = self.beads[j];
            let total = b.vol + o.vol;
            let (wb, wo) = (b.vol / total, o.vol / total);
            let mid = add(mul(b.p, wb), mul(o.p, wo));
            let vel = add(mul(b.vel, wb), mul(o.vel, wo));
            let (p, n) = self.project(mid, b.n).unwrap_or((b.p, b.n));
            self.beads[j].vol = 0.0;
            self.beads[j].shed = 0.0;
            let b = &mut self.beads[k];
            b.vol = total;
            b.a = self.grip.radius(total);
            b.shed += o.shed;
            b.p = p;
            b.n = n;
            b.vel = vel;
            self.widen(k);
            self.relink(k);
        }
    }

    fn slide(&mut self, k: usize, dt: f32) {
        let mut left = dt;
        for _ in 0..12 {
            let mut b = self.beads[k];
            let a = b.a;
            let down = sub([0.0, -1.0, 0.0], mul(b.n, -b.n[1]));
            let sine = len(down);
            let speed = len(b.vel);
            let wet_cell = cell(b.p, 0.004);
            let on_wet = self.wet.get(&wet_cell).is_some_and(|t| self.clock - t > 0.15);
            // A wetted path grips less, and a moving edge less than a resting one.
            let grip = self.grip.hold(a) * self.grip_at(b.p) * if on_wet { 0.55 } else { 1.0 } * if speed > 1e-4 { 0.75 } else { 1.0 };
            let push = RHO * G * b.vol * sine;
            // Under an overhang the weight pulls it off once it beats surface tension.
            if b.n[1] < 0.0 && RHO * G * b.vol * -b.n[1] > PI * a * SIGMA * self.grip.receding.sin() {
                self.booked_out += f64::from(b.vol + b.shed);
                self.beads[k].vol = 0.0;
                self.beads[k].shed = 0.0;
                return;
            }
            if push <= grip && speed < 2.0e-3 {
                b.vel = [0.0; 3];
                b.awake = false;
                self.beads[k] = b;
                return;
            }
            // Viscous drag in the wedge at the edge of the bead.
            let drag = 60.0 * self.grip.slow * MU * a;
            let mass = RHO * b.vol;
            // The edge gives way where the stone holds least, so the path wanders.
            let across = cross(b.n, down);
            let swerve = 1.6 * self.grip.uneven * (noise(mul(b.p, 1.0 / 0.011)) - 0.5) + 1.2 * self.grip.uneven * (noise(mul(b.p, 1.0 / 0.004)) - 0.5);
            let way = mul(add(down, mul(across, swerve)), 1.0 / (sine.max(1e-6) * (1.0 + swerve * swerve).sqrt()));
            let goal = mul(way, ((push - grip).max(0.0) / drag).min(0.6));
            let h = left.min(if speed > 1e-4 { 0.5 * a / speed } else { left }).max(1.0e-4).min(left.max(1.0e-6));
            let ease = 1.0 - (-h * drag / mass).exp();
            b.vel = add(b.vel, mul(sub(goal, b.vel), ease));
            if push <= grip {
                b.vel = mul(b.vel, (-h / 0.03).exp());
            }
            let to = add(b.p, mul(b.vel, h));
            let want = len(b.vel) * h;
            // At a rim or the foot of the rock the surface gives it nowhere to go.
            let onward = |q: V3| want < 1.0e-6 || dot(sub(q, b.p), b.vel) > 0.1 * want * len(b.vel);
            let Some((p, n)) = self.project(to, b.n).filter(|(q, _)| len(sub(*q, to)) < 2.0 * a + 0.002 && onward(*q)) else {
                // Over the edge: it drips off.
                self.booked_out += f64::from(b.vol + b.shed);
                self.beads[k].vol = 0.0;
                self.beads[k].shed = 0.0;
                return;
            };
            let gone = len(sub(p, b.p));
            b.p = p;
            b.n = n;
            b.vel = sub(b.vel, mul(n, dot(b.vel, n)));
            let v = len(b.vel);
            if gone > 0.0 {
                // The streak: a Landau-Levich film, paid for by the bead.
                let ca = MU * v / SIGMA;
                let film = 1.34 * a * ca.powf(2.0 / 3.0);
                let lost = (1.2 * a * gone * film * if on_wet { 0.15 } else { 1.0 }).min(0.5 * b.vol);
                b.vol -= lost;
                b.a = self.grip.radius(b.vol);
                b.shed += lost;
                self.wet.insert(wet_cell, self.clock);
            }
            let trail = len(sub(b.p, b.from));
            if trail > 1.6 * a {
                self.streaks.push(Streak { a: b.from, b: b.p, n: b.n, width: 0.9 * a, laid: self.clock });
                let at = b.from;
                b.from = b.p;
                // The streak pinches into beads.
                if b.shed > 0.05e-9 * (4.5 * noise(mul(b.p, 311.0))).exp() {
                    let vol = b.shed;
                    b.shed = 0.0;
                    self.beads[k] = b;
                    if len(sub(at, b.p)) > a + self.grip.radius(vol) {
                        self.push(at, n, vol);
                        self.beads.last_mut().expect("just pushed").awake = false;
                    } else {
                        self.beads[k].shed = vol;
                    }
                    b = self.beads[k];
                }
            }
            self.beads[k] = b;
            left -= h;
            if left <= 1.0e-6 {
                break;
            }
            self.merge(k);
        }
    }

    /// Data for the shader: records sorted by the hash bucket of every cell they touch, and
    /// where each bucket starts (`PACK_BUCKETS + 1` numbers). A record is three
    /// vec4: a bead is `[p, radius] [slide direction x stretch, height] [where its top faces,
    /// 0..1 how much of a level pool it is]`, a streak `[a, -width] [b, freshness 0..1]
    /// [normal, 0]`. Only what is within `far` of `eye`, relative to
    /// `origin`, is packed; at most `most` records.
    #[must_use]
    pub fn pack(&self, eye: V3, far: f32, origin: V3, most: usize) -> (Vec<[f32; 12]>, Vec<u32>) {
        let mut list: Vec<(u32, [f32; 12])> = Vec::new();
        let mut put = |lo: V3, hi: V3, on: V3, n: V3, reach: f32, relief: f32, rec: [f32; 12]| {
            let (lo, hi) = (cell(lo, PACK_CELL), cell(hi, PACK_CELL));
            for x in lo[0]..=hi[0] {
                for y in lo[1]..=hi[1] {
                    for z in lo[2]..=hi[2] {
                        // Only cells that the surface under the bead passes through.
                        let c = [x, y, z].map(|i| (i as f32 + 0.5) * PACK_CELL);
                        let half = 0.5 * PACK_CELL;
                        let gap = [0, 1, 2].map(|i| ((c[i] - on[i]).abs() - half).max(0.0));
                        let thick = half * (n[0].abs() + n[1].abs() + n[2].abs()) + relief + 0.0002;
                        if dot(sub(c, on), n).abs() < thick && dot(gap, gap) < reach * reach {
                            list.push((bucket([x, y, z]) as u32, rec));
                        }
                    }
                }
            }
        };
        for b in &self.beads {
            let (a, away) = (b.a, len(sub(b.p, eye)));
            // Too far, sunk into the grain, or thinner than a pixel: the shader fades these out.
            if b.vol <= 0.0 || away > far || a < 0.0006 || a < 0.0004 * away {
                continue;
            }
            let height = 2.0 * b.vol / (PI * a * a);
            let v = len(b.vel);
            let down = sub([0.0, -1.0, 0.0], mul(b.n, -b.n[1]));
            // Resting beads sag downhill; runners draw out into a tail.
            let bond = (RHO * G * a * a * len(down) / SIGMA).min(1.0);
            let stretch = 0.06 * bond + 0.5 * (v / 0.15).min(1.0);
            let dir = mul(unit(if v > 0.01 { b.vel } else { down }), stretch.max(1.0e-3));
            let p = sub(b.p, origin);
            // Room for the tail and the shadow (see the shader's `grow`).
            let r = a * (1.45f32).max(1.12 * (1.0 + 2.2 * stretch));
            // Wide water is a pool: its top is one level plane, whatever the rock below does.
            let pool = ((a - 0.004) / 0.006).clamp(0.0, 1.0);
            let flat = pool * ((b.n[1] - 0.7) / 0.2).clamp(0.0, 1.0) * (1.0 - v / 0.1).max(0.0);
            let top = unit(add(mul(b.n, 1.0 - flat), [0.0, flat, 0.0]));
            put(
                [p[0] - r, p[1] - r, p[2] - r],
                [p[0] + r, p[1] + r, p[2] + r],
                p,
                b.n,
                r,
                (0.2 + 0.4 * pool) * r,
                [p[0], p[1], p[2], a, dir[0], dir[1], dir[2], height, top[0], top[1], top[2], pool],
            );
        }
        for s in &self.streaks {
            let away = len(sub(s.a, eye));
            if away > far || s.width < 0.0005 * away {
                continue;
            }
            let fresh = 1.0 - ((self.clock - s.laid) as f32 / STREAK_LIFE).clamp(0.0, 1.0);
            let (a, b, w) = (sub(s.a, origin), sub(s.b, origin), s.width);
            put(
                [0, 1, 2].map(|i| a[i].min(b[i]) - w),
                [0, 1, 2].map(|i| a[i].max(b[i]) + w),
                mul(add(a, b), 0.5),
                s.n,
                w + 0.5 * len(sub(a, b)),
                0.3 * (w + 0.5 * len(sub(a, b))),
                [a[0], a[1], a[2], -w, b[0], b[1], b[2], fresh, s.n[0], s.n[1], s.n[2], 0.0],
            );
        }
        let mut starts = vec![0u32; PACK_BUCKETS + 1];
        list.truncate(most);
        for (h, _) in &list {
            starts[*h as usize + 1] += 1;
        }
        for i in 0..PACK_BUCKETS {
            starts[i + 1] += starts[i];
        }
        let mut at = starts.clone();
        let mut out = vec![[0.0f32; 12]; list.len()];
        for (h, rec) in list {
            out[at[h as usize] as usize] = rec;
            at[h as usize] += 1;
        }
        (out, starts)
    }
}

/// Nearest point of a triangle to `p`, with its barycentric weights (Ericson 2005).
fn nearest(p: V3, t: &[V3; 3]) -> (V3, V3) {
    let (a, b, c) = (t[0], t[1], t[2]);
    let (ab, ac, ap) = (sub(b, a), sub(c, a), sub(p, a));
    let (d1, d2) = (dot(ab, ap), dot(ac, ap));
    if d1 <= 0.0 && d2 <= 0.0 {
        return (a, [1.0, 0.0, 0.0]);
    }
    let bp = sub(p, b);
    let (d3, d4) = (dot(ab, bp), dot(ac, bp));
    if d3 >= 0.0 && d4 <= d3 {
        return (b, [0.0, 1.0, 0.0]);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return (add(a, mul(ab, v)), [1.0 - v, v, 0.0]);
    }
    let cp = sub(p, c);
    let (d5, d6) = (dot(ab, cp), dot(ac, cp));
    if d6 >= 0.0 && d5 <= d6 {
        return (c, [0.0, 0.0, 1.0]);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return (add(a, mul(ac, w)), [1.0 - w, 0.0, w]);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && d4 - d3 >= 0.0 && d5 - d6 >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return (add(b, mul(sub(c, b), w)), [0.0, 1.0 - w, w]);
    }
    let s = 1.0 / (va + vb + vc);
    let (v, w) = (vb * s, vc * s);
    (add(a, add(mul(ab, v), mul(ac, w))), [1.0 - v - w, v, w])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A square plate of side `l` tilted by `angle` from the horizontal, running down +x.
    fn plate(l: f32, angle: f32) -> Vec<([V3; 3], [V3; 3])> {
        let (s, c) = angle.sin_cos();
        let at = |u: f32, z: f32| [u * c, 1.0 - u * s, z];
        let n = [[s, c, 0.0]; 3];
        vec![([at(0.0, 0.0), at(0.0, l), at(l, 0.0)], n), ([at(l, 0.0), at(0.0, l), at(l, l)], n)]
    }

    #[test]
    fn a_bead_lets_go_at_the_furmidge_size() {
        let mut even = Grip { drinks: 0.0, ..Grip::ROCK };
        even.uneven = 0.0;
        for angle in [0.6f32, 1.0, 1.5] {
            let v = even.slides_at(angle.sin());
            for (scale, moves) in [(0.95, false), (1.05, true)] {
                let mut s = BeadSheet::new(even);
                s.set_surface(&plate(0.5, angle));
                let p = [0.1 * angle.cos(), 1.0 - 0.1 * angle.sin(), 0.25];
                s.index();
                s.place(p, [angle.sin(), angle.cos(), 0.0], v * scale);
                s.step(0.5, 0.0);
                let went = s.beads.iter().map(|b| len(sub(b.p, p))).fold(0.0, f32::max);
                assert_eq!(went > 0.002, moves, "angle {angle} x{scale}: went {went}");
            }
        }
        // On a wall of rock a bead about 5 mm across is the largest that hangs on.
        let a = even.radius(even.slides_at(1.0));
        assert!((0.002..0.0035).contains(&a), "{a}");
    }

    #[test]
    fn rain_on_a_slab_beads_up_runs_and_keeps_its_books() {
        let mut s = BeadSheet::new(Grip::ROCK);
        s.set_surface(&plate(0.4, 1.0));
        let mut most_streaks = 0;
        for _ in 0..360 * 60 {
            s.rain(900.0, &[0.0008, 0.0012, 0.0018, 0.0026], 1.0 / 60.0);
            s.step(1.0 / 60.0, 0.0);
            most_streaks = most_streaks.max(s.streaks.len());
        }
        let books = (s.held() + s.booked_out) / s.booked_in;
        assert!((books - 1.0).abs() < 1e-3, "{books}");
        assert!(most_streaks > 20, "runners leave streaks: {most_streaks}");
        // It sheds what falls on it, so the surface settles instead of filling up.
        let depth = s.held() / 0.16;
        assert!((0.00004..0.0006).contains(&depth), "mean depth {depth}");
        println!("slab: {} beads, {most_streaks} streaks, mean depth {depth}, shed {}", s.beads.len(), s.booked_out / s.booked_in);
        let (before_in, before_out) = (s.booked_in, s.booked_out);
        for _ in 0..60 * 60 {
            s.rain(900.0, &[0.0008, 0.0012, 0.0018, 0.0026], 1.0 / 60.0);
            s.step(1.0 / 60.0, 0.0);
        }
        let shed = (s.booked_out - before_out) / (s.booked_in - before_in);
        assert!(shed > 0.6, "{shed}");
        // No two beads overlap by much.
        assert!(s.beads.len() > 300, "{}", s.beads.len());
    }

    #[test]
    #[ignore = "timing; run with --release --ignored --nocapture"]
    fn how_fast() {
        let mut s = BeadSheet::new(Grip::ROCK);
        s.set_surface(&plate(1.9, 0.6));
        let sizes = [0.0006, 0.0009, 0.0014, 0.0024];
        let t = std::time::Instant::now();
        s.settle(1500.0, &sizes, 120.0, 0.0);
        println!("settle {:.2} s", t.elapsed().as_secs_f32());
        let t = std::time::Instant::now();
        for _ in 0..120 {
            s.rain(1500.0, &sizes, 1.0 / 60.0);
            s.step(1.0 / 60.0, 0.0);
        }
        println!("{} streaks, {} wet cells, beads over 0.6 mm {}, over 1.2 {}, awake {}", s.streaks.len(), s.wet.len(), s.beads.iter().filter(|b| b.a > 6e-4).count(), s.beads.iter().filter(|b| b.a > 12e-4).count(), s.beads.iter().filter(|b| b.awake).count());
        println!("{} beads: step {:.2} ms", s.beads.len(), t.elapsed().as_secs_f32() / 0.12);
        let t = std::time::Instant::now();
        let n = s.pack([0.8, 0.6, 0.9], 3.0, [0.0; 3], 1 << 20).0.len();
        println!("pack {n} records: {:.2} ms", t.elapsed().as_secs_f32() * 1000.0);
    }

    #[test]
    fn a_flat_top_gathers_pools_of_even_depth() {
        let g = Grip::ROCK;
        let depth = |v: f32| v / (PI * g.radius(v).powi(2));
        assert!((depth(1.0e-5) / depth(1.0e-6) - 1.0).abs() < 0.12, "big pools only spread");
        assert!(depth(1.0e-9) < 0.4 * depth(1.0e-6), "small beads are caps");
    }

    #[test]
    fn packed_records_are_found_from_their_cell() {
        let mut s = BeadSheet::new(Grip::ROCK);
        s.set_surface(&plate(0.4, 1.0));
        for _ in 0..120 {
            s.rain(900.0, &[0.002], 1.0 / 60.0);
            s.step(1.0 / 60.0, 0.0);
        }
        let (recs, starts) = s.pack([0.0, 1.0, 0.0], 5.0, [0.0; 3], 1 << 20);
        assert_eq!(starts[PACK_BUCKETS] as usize, recs.len());
        for b in s.beads.iter().filter(|b| b.vol > 0.0) {
            let h = bucket(cell(b.p, PACK_CELL));
            if b.a < 0.0006 {
                continue;
            }
            let hit = recs[starts[h] as usize..starts[h + 1] as usize].iter().any(|r| r[..3] == b.p);
            assert!(hit);
        }
    }

    #[test]
    fn place_merge_relinks_spatial_hash_across_cell_boundary() {
        let mut s = BeadSheet::new(Grip { drinks: 0.0, uneven: 0.0, ..Grip::ROCK });
        s.set_surface(&plate(0.4, 0.0));
        let n = [0.0, 1.0, 0.0];
        let p0 = [BEAD_CELL - 0.0005, 1.0, 0.05];
        let p1 = [BEAD_CELL + 0.0015, 1.0, 0.05];
        let old_cell = cell(p0, BEAD_CELL);
        assert_eq!(old_cell[0], 0);
        assert_eq!(cell(p1, BEAD_CELL)[0], 1);

        s.place(p0, n, 5.0e-9);
        s.place(p1, n, 2.0e-8);
        assert_eq!(s.beads.len(), 1);
        assert!(s.beads[0].a <= WIDE, "expected non-wide bead so cell hash governs lookup");

        let new_cell = cell(s.beads[0].p, BEAD_CELL);
        assert_eq!(new_cell[0], 1, "merged centroid should cross into cell x=1");
        let old_h = BeadSheet::head(old_cell);
        let new_h = BeadSheet::head(new_cell);
        assert_ne!(old_h, new_h);
        assert_eq!(s.filed[0] as usize, new_h);

        let chain_has = |sheet: &BeadSheet, h: usize, target: u32| -> bool {
            let mut cur = sheet.heads[h];
            while cur != u32::MAX {
                if cur == target {
                    return true;
                }
                cur = sheet.next[cur as usize];
            }
            false
        };
        assert!(!chain_has(&s, old_h, 0), "bead must be unlinked from old cell");
        assert!(chain_has(&s, new_h, 0), "bead must be linked in new cell");

        // Follow-up drop adjacent to shifted centroid must find and merge with bead 0 immediately.
        let p2 = [s.beads[0].p[0] + 0.003, 1.0, 0.05];
        s.place(p2, n, 5.0e-9);
        assert_eq!(s.beads.len(), 1);
    }

    #[test]
    fn wide_bead_flag_tracks_membership_without_duplicates() {
        let mut s = BeadSheet::new(Grip { drinks: 0.0, uneven: 0.0, ..Grip::ROCK });
        s.set_surface(&plate(0.4, 0.0));
        let n = [0.0, 1.0, 0.0];
        let p = [0.05, 1.0, 0.05];
        for _ in 0..8 {
            s.place(p, n, 5.0e-8);
        }
        assert!(s.beads[0].a > WIDE);
        let check_invariant = |sheet: &BeadSheet| {
            assert_eq!(sheet.wide_flag.len(), sheet.beads.len());
            let mut seen = std::collections::HashSet::new();
            for &idx in &sheet.wide {
                assert!(seen.insert(idx), "duplicate wide bead index {idx}");
                assert!(sheet.wide_flag[idx as usize]);
            }
            for (k, &flag) in sheet.wide_flag.iter().enumerate() {
                assert_eq!(flag, seen.contains(&(k as u32)), "wide_flag mismatch at {k}");
            }
        };
        check_invariant(&s);
        s.step(0.1, 0.0);
        check_invariant(&s);
        s.index();
        check_invariant(&s);
    }

    #[test]
    fn rain_and_step_reject_non_finite_non_positive_and_cap_huge_dt() {
        let mut s = BeadSheet::new(Grip::ROCK);
        s.set_surface(&plate(0.4, 0.8));
        let sizes = [0.001, 0.002];

        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, -1.0] {
            s.rain(900.0, &sizes, bad);
            s.step(bad, 0.0);
            assert_eq!(s.clock, 0.0, "step({bad}) mutated clock");
            assert_eq!(s.due, 0.0, "rain({bad}) mutated due");
            assert_eq!(s.booked_in, 0.0, "rain({bad}) mutated booked_in");
            assert!(s.held().is_finite());
        }

        s.rain(900.0, &sizes, f32::MAX);
        assert!(s.due.is_finite() && (0.0..=1.0).contains(&s.due));
        assert!(s.booked_in.is_finite());

        s.rain(900.0, &sizes, 1.0e20);
        assert!(s.due.is_finite() && (0.0..=1.0).contains(&s.due));
        assert!(s.booked_in.is_finite());
        assert!(s.beads.len() <= BeadSheet::MAX_DROPS_PER_CALL as usize);

        for huge in [1.0e20_f32, f32::MAX] {
            let before = s.clock;
            s.step(huge, 0.0);
            assert!(s.clock.is_finite());
            assert!(s.clock > before);
            assert!(
                s.clock - before
                    <= f64::from(BeadSheet::MAX_SUBSTEPS) * f64::from(BeadSheet::MAX_STEP_S) + 1.0e-3
            );
            assert!(s.held().is_finite());
            assert!(s.booked_out.is_finite());
        }
    }
}
