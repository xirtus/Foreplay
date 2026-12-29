//! The walled Mediterranean hill town on the NW plateau.
//!
//! Row houses are packed shoulder to shoulder along every radial street, ring
//! lane and the plaza rim (oriented-rectangle packing on an occupancy grid),
//! with rear annexes stepping down into courtyard gardens. Houses are stucco
//! or bare limestone with terracotta hip / gable roofs or roof terraces,
//! recessed windows with painted shutters, stone sills, quoins, balconies.
//! The plaza holds a domed church with a campanile, a fountain, benches and
//! cafe umbrellas; a crenellated limestone wall with battered base, round and
//! square towers and arched gatehouses rings the town. Street lamps and wall
//! lanterns are instanced.

use crate::layout::Layout;
use crate::scene::CheckActive;
use rayon::prelude::*;
use crate::mesh::{mat, Content, Instance, InstancedSet, Mesh, Paint, Rng};
use crate::townlife::{Anchor, Kind};
use foreplay_riviera::house::{Hole, MarkKind};
use bevy_math::{Vec2, Vec3};
use std::f32::consts::{FRAC_PI_2, PI, TAU};

const RADIAL_HW: f32 = 2.8;
const RING_HW: f32 = 2.0;
const PLAZA_RIM_HW: f32 = 0.7;
const SETBACK: f32 = 0.3;
/// Distance from the wall centre line that houses keep clear of.
const WALL_MARGIN: f32 = 4.8;

// ============================================================================
// Geometry helpers
// ============================================================================

fn paint(mat: u32, rgb: [f32; 3]) -> Paint {
    Paint::new(mat, rgb)
}

fn mul3(a: [f32; 3], k: f32) -> [f32; 3] {
    [a[0] * k, a[1] * k, a[2] * k]
}

/// Multiply colour by a shared brightness factor and small per channel jitter.
fn jitter(rng: &mut Rng, c: [f32; 3], bright: f32, hue: f32) -> [f32; 3] {
    let k = 1.0 + rng.range(-bright, bright);
    [
        (c[0] * k * (1.0 + rng.range(-hue, hue))).max(0.0),
        (c[1] * k * (1.0 + rng.range(-hue, hue))).max(0.0),
        (c[2] * k * (1.0 + rng.range(-hue, hue))).max(0.0),
    ]
}

/// Local frame: origin, x (right), z (forward / outward), y is world up.
#[derive(Clone, Copy, Debug)]
struct Fr {
    o: Vec3,
    x: Vec3,
    z: Vec3,
}

impl Fr {
    fn new(o: Vec3, fwd: Vec2) -> Self {
        let z = Vec3::new(fwd.x, 0.0, fwd.y).normalize();
        Self { o, x: Vec3::Y.cross(z), z }
    }
    fn p(&self, x: f32, y: f32, z: f32) -> Vec3 {
        self.o + self.x * x + Vec3::Y * y + self.z * z
    }
    /// Sub-frame at local (x, y, z), rotated by `yaw` about +Y (yaw = +pi/2 turns z onto x).
    fn sub(&self, x: f32, y: f32, z: f32, yaw: f32) -> Fr {
        let (s, c) = yaw.sin_cos();
        Fr { o: self.p(x, y, z), x: self.x * c - self.z * s, z: self.x * s + self.z * c }
    }
}

// ============================================================================
// Occupancy grid and lot packing
// ============================================================================

const G_FREE: u32 = 0;
const G_STREET: u32 = 1;
const G_BLOCK: u32 = 2;
const G_LOT0: u32 = 10;

struct OccGrid {
    o: Vec2,
    n: usize,
    cell: f32,
    d: Vec<u32>,
    /// Frontage band: street index + 1 of the nearest street whose edge is within BAND m.
    band: Vec<u8>,
    bd: Vec<f32>,
}

const BAND: f32 = 5.8;

impl OccGrid {
    fn new(center: Vec2, half: f32, cell: f32) -> Self {
        let n = (2.0 * half / cell).ceil() as usize;
        Self { o: center - Vec2::splat(half), n, cell, d: vec![G_FREE; n * n], band: vec![0; n * n], bd: vec![f32::MAX; n * n] }
    }
    fn get(&self, p: Vec2) -> u32 {
        let q = (p - self.o) / self.cell;
        if q.x < 0.0 || q.y < 0.0 {
            return G_BLOCK;
        }
        let (i, j) = (q.x as usize, q.y as usize);
        if i >= self.n || j >= self.n {
            return G_BLOCK;
        }
        self.d[j * self.n + i]
    }
    fn center(&self, i: usize, j: usize) -> Vec2 {
        self.o + Vec2::new((i as f32 + 0.5) * self.cell, (j as f32 + 0.5) * self.cell)
    }
    fn range(&self, lo: Vec2, hi: Vec2) -> (usize, usize, usize, usize) {
        let a = ((lo - self.o) / self.cell).floor().max(Vec2::ZERO);
        let b = ((hi - self.o) / self.cell).ceil().min(Vec2::splat(self.n as f32 - 1.0));
        (a.x as usize, a.y as usize, b.x.max(0.0) as usize, b.y.max(0.0) as usize)
    }
    /// Visit cells whose centre is inside the oriented rectangle (shrunk by `shrink`).
    fn for_rect(&self, c: Vec2, fwd: Vec2, w: f32, d: f32, shrink: f32, mut f: impl FnMut(usize) -> bool) -> bool {
        let side = Vec2::new(fwd.y, -fwd.x);
        let hw = 0.5 * w - shrink;
        let hd = 0.5 * d - shrink;
        let ext = Vec2::new((side.x * hw).abs() + (fwd.x * hd).abs(), (side.y * hw).abs() + (fwd.y * hd).abs());
        let (i0, j0, i1, j1) = self.range(c - ext, c + ext);
        for j in j0..=j1 {
            for i in i0..=i1 {
                let q = self.center(i, j) - c;
                if q.dot(side).abs() <= hw && q.dot(fwd).abs() <= hd && !f(j * self.n + i) {
                    return false;
                }
            }
        }
        true
    }
    fn fits(&self, c: Vec2, fwd: Vec2, w: f32, d: f32, ignore: u32, own_band: u8) -> bool {
        let mut shared = 0usize;
        let mut total = 0usize;
        let ok = self.for_rect(c, fwd, w, d, 0.12, |k| {
            let v = self.d[k];
            let b = self.band[k];
            total += 1;
            if ignore >= G_LOT0 && v == ignore {
                shared += 1;
            }
            (v == G_FREE || (ignore >= G_LOT0 && v == ignore)) && (own_band == 0 || b == 0 || b == own_band)
        });
        // small wedge overlaps with the previous house of a curved row are tolerated
        ok && shared * 40 <= total
    }
    fn band_dist(&mut self, k: usize, e: f32, id: u8) {
        if (0.0..BAND).contains(&e) && e < self.bd[k] {
            self.bd[k] = e;
            self.band[k] = id;
        }
    }
    fn stamp_band(&mut self, a: Vec2, b: Vec2, hw: f32, id: u8) {
        let r = hw + BAND;
        let (i0, j0, i1, j1) = self.range(a.min(b) - Vec2::splat(r), a.max(b) + Vec2::splat(r));
        for j in j0..=j1 {
            for i in i0..=i1 {
                let p = self.center(i, j);
                let e = seg_dist(p, a, b) - hw;
                self.band_dist(j * self.n + i, e, id);
            }
        }
    }
    fn stamp(&mut self, c: Vec2, fwd: Vec2, w: f32, d: f32, id: u32, overwrite: bool) {
        let mut cells = Vec::new();
        self.for_rect(c, fwd, w, d, 0.0, |k| {
            cells.push(k);
            true
        });
        for k in cells {
            if overwrite || self.d[k] == G_FREE {
                self.d[k] = id;
            }
        }
    }
    fn stamp_capsule(&mut self, a: Vec2, b: Vec2, r: f32, id: u32) {
        let (i0, j0, i1, j1) = self.range(a.min(b) - Vec2::splat(r), a.max(b) + Vec2::splat(r));
        for j in j0..=j1 {
            for i in i0..=i1 {
                let p = self.center(i, j);
                if seg_dist(p, a, b) < r {
                    self.d[j * self.n + i] = id;
                }
            }
        }
    }
}

fn seg_dist(p: Vec2, a: Vec2, b: Vec2) -> f32 {
    let ab = b - a;
    let t = ((p - a).dot(ab) / ab.length_squared().max(1e-6)).clamp(0.0, 1.0);
    (a + ab * t).distance(p)
}

fn v2(p: Vec3) -> Vec2 {
    Vec2::new(p.x, p.z)
}

struct Street {
    pts: Vec<Vec2>,
    cum: Vec<f32>,
    hw: f32,
    closed: bool,
    /// allowed sides (+1 = left normal, -1 = right normal)
    sides: Vec<f32>,
}

impl Street {
    fn new(pts: Vec<Vec2>, hw: f32, closed: bool) -> Self {
        let mut cum = vec![0.0];
        let n = pts.len();
        let segs = if closed { n } else { n - 1 };
        for i in 0..segs {
            let l = pts[i].distance(pts[(i + 1) % n]);
            cum.push(cum.last().copied().unwrap_or(0.0) + l);
        }
        Self { pts, cum, hw, closed, sides: vec![1.0, -1.0] }
    }
    fn len(&self) -> f32 {
        self.cum.last().copied().unwrap_or(0.0)
    }
    fn at(&self, s: f32) -> (Vec2, Vec2) {
        let l = self.len();
        let s = if self.closed { s.rem_euclid(l) } else { s.clamp(0.0, l) };
        let n = self.pts.len();
        let mut k = self.cum.partition_point(|c| *c <= s).saturating_sub(1);
        k = k.min(self.cum.len() - 2);
        let a = self.pts[k];
        let b = self.pts[(k + 1) % n];
        let seg = (self.cum[k + 1] - self.cum[k]).max(1e-5);
        let t = ((s - self.cum[k]) / seg).clamp(0.0, 1.0);
        // tangent: blend with neighbours for smooth curvature
        let dir = (b - a).normalize_or_zero();
        (a.lerp(b, t), dir)
    }
}

/// A planned house footprint.
#[derive(Clone, Copy, Debug)]
struct HLot {
    c: Vec2,
    fwd: Vec2,
    w: f32,
    d: f32,
    floors: u32,
    seed: u64,
    id: u32,
    /// Distance from the plaza centre.
    r: f32,
    annex: bool,
    var: HouseVariant,
}

/// Regional house type for `build_house`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HouseVariant {
    /// Hill-town row house (stucco or limestone, terracotta roofs).
    Town,
    /// Harbour house: brighter painted plaster, tiled roofs, more shops.
    Harbour,
    /// Harbour-front house with a ground-floor arcade (portico) and a cafe or shop behind it.
    Arcade,
    /// Whitewashed Cycladic cube: flat roof terrace, blue doors and shutters.
    Cyclades,
}

struct TownPlan {
    lots: Vec<HLot>,
    grid: OccGrid,
    streets: Vec<Street>,
    /// Gate: position on the wall line, street direction (outward), wall arc parameter.
    gates: Vec<(Vec2, Vec2)>,
    wall_r: Vec<f32>,
}

/// Wall radius around the plaza at angle `a` (wall points are uniform in angle).
fn wall_radius(wall_r: &[f32], a: f32) -> f32 {
    let n = wall_r.len();
    let f = a.rem_euclid(TAU) / TAU * n as f32;
    let i = f.floor() as usize % n;
    let t = f - f.floor();
    wall_r[i] * (1.0 - t) + wall_r[(i + 1) % n] * t
}

fn church_frame(lay: &Layout) -> Fr {
    let t = &lay.town;
    let fwd = Vec2::new(t.church_yaw.sin(), t.church_yaw.cos());
    Fr::new(Vec3::new(t.church.x, 0.0, t.church.z), fwd)
}

fn plan_town(lay: &Layout) -> TownPlan {
    let t = &lay.town;
    let p2 = v2(t.plaza);
    let pr = t.plaza_radius;
    let mut grid = OccGrid::new(p2, t.radius + 22.0, 0.25);

    // wall radius table
    let wall_r: Vec<f32> = t.wall.iter().map(|w| v2(*w).distance(p2)).collect();

    // streets
    let mut streets = Vec::new();
    {
        let mut rim = Vec::new();
        for k in 0..64 {
            let a = k as f32 / 64.0 * TAU;
            rim.push(p2 + Vec2::new(a.cos(), a.sin()) * pr);
        }
        let mut s = Street::new(rim, PLAZA_RIM_HW, true);
        // outward side only: for a CCW circle the left normal points inward
        s.sides = vec![-1.0];
        streets.push(s);
    }
    for r in &t.radials {
        streets.push(Street::new(r.iter().map(|p| v2(*p)).collect(), RADIAL_HW, false));
    }
    for r in &t.rings {
        streets.push(Street::new(r.iter().map(|p| v2(*p)).collect(), RING_HW, true));
    }

    // --- blocked areas
    let n = grid.n;
    for j in 0..n {
        for i in 0..n {
            let c = grid.center(i, j);
            let d = c - p2;
            let r = d.length();
            let k = j * n + i;
            grid.band_dist(k, r - pr - PLAZA_RIM_HW, 1);
            if r < pr + PLAZA_RIM_HW {
                grid.d[k] = G_STREET;
            } else if r > wall_radius(&wall_r, d.y.atan2(d.x)) - WALL_MARGIN {
                grid.d[k] = G_BLOCK;
            }
        }
    }
    for (si, st) in streets.iter().enumerate().skip(1) {
        let np = st.pts.len();
        let segs = if st.closed { np } else { np - 1 };
        for i in 0..segs {
            grid.stamp_capsule(st.pts[i], st.pts[(i + 1) % np], st.hw, G_STREET);
            grid.stamp_band(st.pts[i], st.pts[(i + 1) % np], st.hw, si as u8 + 1);
        }
    }
    // church plot
    let cf = church_frame(lay);
    let cc = v2(cf.p(1.0, 0.0, -1.2));
    grid.stamp(cc, v2(cf.z), 27.0, 30.0, G_BLOCK, true);

    // gates: where each radial crosses the wall
    let mut gates = Vec::new();
    for r in &t.radials {
        for w in r.windows(2) {
            let (a, b) = (v2(w[0]), v2(w[1]));
            let fa = a.distance(p2) - wall_radius(&wall_r, (a - p2).y.atan2((a - p2).x));
            let fb = b.distance(p2) - wall_radius(&wall_r, (b - p2).y.atan2((b - p2).x));
            if fa <= 0.0 && fb > 0.0 {
                let tt = fa / (fa - fb);
                gates.push((a.lerp(b, tt), (b - a).normalize()));
                break;
            }
        }
    }

    // --- pack lots along streets
    let mut lots: Vec<HLot> = Vec::new();
    let mut rng = Rng::new(0x70_57_11);
    let pass_cfg: [(f32, f32, f32, f32, f32); 2] = [(4.8, 9.0, 7.5, 12.0, 0.9), (4.2, 6.5, 6.0, 10.0, 0.5)];
    for (pass, &(wmin, wmax, dmin, dmax, step)) in pass_cfg.iter().enumerate() {
        let nstreets = streets.len();
        let n_rings = t.rings.len();
        // rings first (continuous frontage), then the plaza rim, then the radials
        let order: Vec<usize> = std::iter::once(0).chain(nstreets - n_rings..nstreets).chain(1..nstreets - n_rings).collect();
        for &si in &order {
            let st = &streets[si];
            for &side in &st.sides {
                let mut s = if pass == 0 { rng.range(0.0, 2.0) } else { 0.0 };
                let mut prev = 0u32;
                let mut prev_floors = 0u32;
                let end = st.len() - if st.closed { 0.0 } else { 2.0 };
                while s < end {
                    let w = wmin + (wmax - wmin) * rng.f().powf(1.2);
                    let d = rng.range(dmin, dmax);
                    let mut placed = false;
                    let mut cands: Vec<(f32, f32)> = Vec::new();
                    for fw in [1.0f32, 0.75, 0.55] {
                        let w2 = (w * fw).max(wmin.min(4.5));
                        let mut d2 = d;
                        while d2 >= 4.6 {
                            cands.push((w2, d2));
                            d2 -= 0.8;
                        }
                    }
                    for (w2, d2) in cands {
                        let (p, tg) = st.at(s + w2 * 0.5);
                        let nrm = Vec2::new(-tg.y, tg.x) * side;
                        let front = p + nrm * (st.hw + SETBACK);
                        let c = front + nrm * (0.5 * d2);
                        let fwd = -nrm;
                        if !grid.fits(c, fwd, w2, d2, prev, if pass == 0 && si > 0 { si as u8 + 1 } else { 0 }) {
                            continue;
                        }
                        // terrain sanity: not too steep across the lot
                        let side_v = Vec2::new(fwd.y, -fwd.x);
                        let mut lo = f32::MAX;
                        let mut hi = f32::MIN;
                        for (sx, sz) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                            let q = c + side_v * (sx * 0.5 * w2) + fwd * (sz * 0.5 * d2);
                            let h = lay.h(q.x, q.y);
                            lo = lo.min(h);
                            hi = hi.max(h);
                        }
                        if hi - lo > 4.5 {
                            continue;
                        }
                        let id = G_LOT0 + lots.len() as u32;
                        grid.stamp(c, fwd, w2, d2, id, false);
                        let r = c.distance(p2);
                        let base = if r < 36.0 {
                            3.5
                        } else if r < 62.0 {
                            2.9
                        } else {
                            2.45
                        };
                        let mut floors = (base + rng.range(-0.9, 0.9)).round().clamp(2.0, 4.0) as u32;
                        if floors == prev_floors && rng.f() < 0.6 {
                            floors = if floors >= 4 || (floors == 3 && rng.f() < 0.5) { floors - 1 } else { floors + 1 };
                        }
                        prev_floors = floors;
                        lots.push(HLot {
                            c,
                            fwd,
                            w: w2,
                            d: d2,
                            floors,
                            seed: (si as u64) << 40 ^ (lots.len() as u64 * 7919) ^ 0x51ED,
                            id,
                            r,
                            annex: false,
                            var: HouseVariant::Town,
                        });
                        prev = id;
                        s += w2 + if rng.f() < 0.7 { 0.0 } else { rng.range(0.0, 0.15) };
                        placed = true;
                        break;
                    }
                    if !placed {
                        s += step;
                        prev = 0;
                        prev_floors = 0;
                    }
                }
            }
        }
    }

    // --- back-to-back houses facing the courtyards behind the street rows
    let n_front = lots.len();
    for k in 0..n_front {
        let l = lots[k];
        let mut r2 = Rng::new(l.seed ^ 0xB2B);
        let side_v = Vec2::new(l.fwd.y, -l.fwd.x);
        let fwd = -l.fwd;
        let mut done = false;
        for w in [r2.range(5.0, 8.0), 5.0, 4.3] {
            if done {
                break;
            }
            let w = w.min(l.w + 1.5);
            for off in [0.0f32, -0.5 * (l.w - w), 0.5 * (l.w - w)] {
                if done {
                    break;
                }
                let mut d = r2.range(6.5, 9.5);
                while d >= 5.0 {
                    let c = l.c - l.fwd * (0.5 * l.d + 0.5 * d) + side_v * off;
                    // a small courtyard must stay open in front of it
                    let court = c + fwd * (0.5 * d + 1.6);
                    if grid.fits(c, fwd, w, d, l.id, 0) && grid.fits(court, fwd, w * 0.8, 3.0, 0, 0) {
                        let id = G_LOT0 + lots.len() as u32;
                        grid.stamp(c, fwd, w, d, id, false);
                        let floors = (2.0 + r2.f() * 1.6).floor().clamp(2.0, l.floors.max(2) as f32) as u32;
                        lots.push(HLot { c, fwd, w, d, floors, seed: l.seed ^ 0xB2B2_0000, id, r: c.distance(p2), annex: false, var: HouseVariant::Town });
                        done = true;
                        break;
                    }
                    d -= 1.0;
                }
            }
        }
    }

    // --- rear annexes stepping into the courtyards
    let n_main = lots.len();
    for k in 0..n_main {
        let l = lots[k];
        let mut r2 = Rng::new(l.seed ^ 0xA22E);
        if r2.f() > 0.55 || l.floors < 2 {
            continue;
        }
        let wa = l.w * r2.range(0.45, 0.85);
        let da = r2.range(3.0, 5.5);
        let side_v = Vec2::new(l.fwd.y, -l.fwd.x);
        let off = (l.w - wa) * 0.5 * if r2.f() < 0.5 { -1.0 } else { 1.0 };
        let c = l.c - l.fwd * (0.5 * l.d + 0.5 * da) + side_v * off;
        if !grid.fits(c, l.fwd, wa, da, l.id, 0) {
            continue;
        }
        let id = G_LOT0 + lots.len() as u32;
        grid.stamp(c, l.fwd, wa, da, id, false);
        let floors = (l.floors - 1).clamp(1, 2);
        let floors = if floors == 2 && r2.f() < 0.5 { 1 } else { floors };
        lots.push(HLot { c, fwd: l.fwd, w: wa, d: da, floors, seed: l.seed ^ 0xABCD_EF01, id, r: c.distance(p2), annex: true, var: HouseVariant::Town });
    }

    TownPlan { lots, grid, streets, gates, wall_r }
}

// ============================================================================
// Houses
// ============================================================================

const PLASTERS: [[f32; 3]; 14] = [
    [0.93, 0.90, 0.83], // warm white
    [0.95, 0.93, 0.88], // white
    [0.91, 0.87, 0.78], // off white
    [0.92, 0.84, 0.68], // cream
    [0.90, 0.80, 0.62], // cream
    [0.87, 0.75, 0.55], // sand
    [0.84, 0.66, 0.40], // ochre
    [0.80, 0.58, 0.34], // deep ochre
    [0.93, 0.74, 0.58], // pale apricot
    [0.90, 0.68, 0.52], // apricot
    [0.86, 0.68, 0.64], // faded rose
    [0.74, 0.78, 0.76], // pale grey green
    [0.90, 0.85, 0.62], // pale yellow
    [0.80, 0.72, 0.70], // faded mauve
];
const PLASTER_W: [f32; 14] = [3.0, 2.0, 2.0, 2.5, 2.0, 2.0, 1.4, 0.8, 1.6, 1.2, 0.8, 0.5, 1.0, 0.4];

const SHUTTERS: [[f32; 3]; 10] = [
    [0.10, 0.26, 0.14], // green
    [0.06, 0.16, 0.09], // dark green
    [0.30, 0.40, 0.30], // faded grey green
    [0.09, 0.21, 0.38], // blue
    [0.30, 0.46, 0.56], // faded light blue
    [0.30, 0.17, 0.08], // brown
    [0.18, 0.10, 0.05], // dark brown
    [0.44, 0.13, 0.08], // faded red
    [0.08, 0.28, 0.28], // teal
    [0.62, 0.60, 0.55], // weathered grey
];

const STONES: [[f32; 3]; 4] = [[0.92, 0.88, 0.80], [0.88, 0.83, 0.72], [0.84, 0.80, 0.74], [0.95, 0.92, 0.86]];

const AWNINGS: [[f32; 3]; 6] = [[0.85, 0.80, 0.68], [0.12, 0.28, 0.16], [0.45, 0.08, 0.08], [0.10, 0.16, 0.35], [0.80, 0.55, 0.20], [0.70, 0.30, 0.20]];

fn pick_weighted(rng: &mut Rng, w: &[f32]) -> usize {
    let tot: f32 = w.iter().sum();
    let mut x = rng.f() * tot;
    for (i, wi) in w.iter().enumerate() {
        if x < *wi {
            return i;
        }
        x -= wi;
    }
    w.len() - 1
}

struct Style {
    wall: Paint,
    stone: Paint,
    shutter: Paint,
    door: Paint,
    frame: Paint,
    glass: Paint,
    is_stone: bool,
}

struct HouseSink<'a> {
    m: &'a mut Mesh,
    lanterns: &'a mut Vec<Instance>,
    /// PCG scatter anchors for plants and props (townlife.rs).
    life: &'a mut Vec<Anchor>,
}

/// Exposure of a lot's sides: [left (-x), right (+x), back (-z)].
fn exposure(plan: &TownPlan, l: &HLot) -> [bool; 3] {
    let side = Vec2::new(l.fwd.y, -l.fwd.x);
    let own = |v: u32| v == l.id;
    let open = |v: u32| v < G_LOT0;
    let mut e = [false; 3];
    for (k, sx) in [(0usize, -1.0f32), (1, 1.0)] {
        let mut cnt = 0;
        for f in [-0.3f32, 0.0, 0.3] {
            let q = l.c + side * (sx * (0.5 * l.w + 0.45)) + l.fwd * (f * l.d);
            let v = plan.grid.get(q);
            if open(v) && !own(v) {
                cnt += 1;
            }
        }
        e[k] = cnt >= 2;
    }
    let mut cnt = 0;
    for f in [-0.3f32, 0.0, 0.3] {
        let q = l.c - l.fwd * (0.5 * l.d + 0.45) + side * (f * l.w);
        if open(plan.grid.get(q)) {
            cnt += 1;
        }
    }
    e[2] = cnt >= 2;
    e
}

/// Harbour fronts: saturated lime washes (ochre, oxblood, rose, sky, mint, cream).
const HARBOUR_PLASTERS: [[f32; 3]; 11] = [
    [0.90, 0.68, 0.30], // ochre yellow
    [0.93, 0.80, 0.45], // straw
    [0.74, 0.36, 0.24], // pompeian red
    [0.88, 0.58, 0.50], // salmon
    [0.92, 0.72, 0.68], // rose
    [0.62, 0.74, 0.80], // sky blue
    [0.66, 0.78, 0.64], // mint
    [0.94, 0.90, 0.80], // cream
    [0.95, 0.93, 0.88], // white
    [0.84, 0.56, 0.32], // burnt orange
    [0.86, 0.80, 0.56], // pale yellow
];
const HARBOUR_PLASTER_W: [f32; 11] = [2.0, 1.6, 1.0, 1.4, 1.2, 0.8, 0.7, 1.6, 1.0, 0.9, 1.2];

/// Cycladic paint for doors, shutters and domes: cobalt, aegean, turquoise,
/// the odd green or oxblood.
const CYC_PAINTS: [[f32; 3]; 6] = [[0.04, 0.17, 0.50], [0.06, 0.26, 0.62], [0.05, 0.42, 0.55], [0.12, 0.32, 0.70], [0.10, 0.30, 0.16], [0.38, 0.08, 0.06]];
const CYC_PAINT_W: [f32; 6] = [3.0, 3.0, 1.4, 1.6, 0.6, 0.5];
/// Lime whitewash.
const WHITEWASH: [f32; 3] = [0.96, 0.955, 0.93];

fn make_style_var(rng: &mut Rng, annex_of: Option<&Style>, var: HouseVariant) -> Style {
    match var {
        HouseVariant::Town => make_style(rng, annex_of),
        HouseVariant::Harbour | HouseVariant::Arcade => {
            let mut st = make_style(rng, annex_of);
            if !st.is_stone || rng.f() < 0.6 {
                let c = HARBOUR_PLASTERS[pick_weighted(rng, &HARBOUR_PLASTER_W)];
                st.wall = paint(mat::PLASTER, jitter(rng, c, 0.05, 0.03));
                st.is_stone = false;
            }
            // harbour shutters: mostly green, some teal and blue
            let sh = *rng.pick(&[[0.10f32, 0.26, 0.14], [0.06, 0.20, 0.10], [0.08, 0.28, 0.28], [0.09, 0.21, 0.38], [0.10, 0.26, 0.14]]);
            st.shutter = paint(mat::LOUVRE, jitter(rng, sh, 0.12, 0.08));
            st
        }
        HouseVariant::Cyclades => {
            let w = jitter(rng, WHITEWASH, 0.02, 0.01);
            let c = CYC_PAINTS[pick_weighted(rng, &CYC_PAINT_W)];
            let c2 = if rng.f() < 0.75 { c } else { CYC_PAINTS[pick_weighted(rng, &CYC_PAINT_W)] };
            Style {
                wall: paint(mat::PLASTER, w),
                // sills, copings and steps are whitewashed too
                stone: paint(mat::PLASTER, mul3(w, 0.98)),
                shutter: paint(mat::LOUVRE, jitter(rng, c2, 0.1, 0.05)),
                door: paint(mat::WOOD_PAINT, jitter(rng, c, 0.1, 0.05)),
                frame: { let fc = if rng.f() < 0.7 { [0.92, 0.92, 0.9] } else { c }; paint(mat::WOOD_PAINT, jitter(rng, fc, 0.04, 0.02)) },
                glass: paint(mat::GLASS_DARK, jitter(rng, [1.0, 1.0, 1.0], 0.1, 0.03)),
                is_stone: false,
            }
        }
    }
}

fn make_style(rng: &mut Rng, annex_of: Option<&Style>) -> Style {
    let is_stone = rng.f() < 0.17;
    let wall = if let Some(s) = annex_of {
        let mut p = s.wall;
        if rng.f() < 0.4 {
            let c = PLASTERS[pick_weighted(rng, &PLASTER_W)];
            p.color = [c[0], c[1], c[2], 1.0];
            p.mat = mat::PLASTER;
        }
        p
    } else if is_stone {
        { let c = *rng.pick(&STONES); paint(mat::ASHLAR, jitter(rng, c, 0.06, 0.03)) }
    } else {
        let c = PLASTERS[pick_weighted(rng, &PLASTER_W)];
        paint(mat::PLASTER, jitter(rng, c, 0.05, 0.03))
    };
    let sc0 = *rng.pick(&STONES);
    let stone_c = jitter(rng, sc0, 0.05, 0.02);
    let sh = *rng.pick(&SHUTTERS);
    let shutter = paint(mat::LOUVRE, jitter(rng, sh, 0.12, 0.08));
    let door_c = if rng.f() < 0.5 { jitter(rng, sh, 0.1, 0.05) } else { jitter(rng, [0.24, 0.13, 0.06], 0.25, 0.1) };
    let frame_c = if rng.f() < 0.6 { jitter(rng, [0.86, 0.84, 0.78], 0.05, 0.02) } else { jitter(rng, sh, 0.1, 0.05) };
    Style {
        wall,
        stone: paint(mat::DRESSED_STONE, stone_c),
        shutter,
        door: paint(mat::WOOD_PAINT, door_c),
        frame: paint(mat::WOOD_PAINT, frame_c),
        glass: paint(mat::GLASS_DARK, jitter(rng, [1.0, 1.0, 1.0], 0.1, 0.03)),
        is_stone,
    }
}

/// How a house stands on its lot.
struct Footing {
    role: &'static str,
    lot: crate::riviera::Lot,
    /// Height of its floor, and of the foot of its walls.
    y_f: f32,
    y_base: f32,
}

fn footing(lay: &Layout, plan: &TownPlan, l: &HLot) -> Footing {
    let fr = Fr::new(Vec3::new(l.c.x, 0.0, l.c.y), l.fwd);
    let (hw, hd) = (0.5 * l.w, 0.5 * l.d);
    let expo = exposure(plan, l);
    let cyc = l.var == HouseVariant::Cyclades;

    // ground
    let mut gmin = f32::MAX;
    for (sx, sz) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0), (0.0, 0.0)] {
        let q = fr.p(sx * hw, 0.0, sz * hd);
        gmin = gmin.min(lay.h(q.x, q.z));
    }
    let gfront = [-0.8, 0.0, 0.8].iter().map(|x| fr.p(hw * x, 0.0, hd + 0.4)).map(|q| lay.h(q.x, q.z)).fold(f32::MIN, f32::max);
    let y_f = if l.annex { lay.h(l.c.x, l.c.y) + 0.1 } else { gfront + 0.12 };
    let y_base = gmin.min(y_f) - 0.4;

    // an outside stair up a side lane
    let mut sr = Rng::new(l.seed ^ 0x57A1_2);
    let stair = if expo[0] { Some(true) } else if expo[1] { Some(false) } else { None };
    let stair = stair.filter(|_| l.floors >= 2 && !l.annex && l.var != HouseVariant::Arcade && sr.f() < if cyc { 0.6 } else { 0.3 }).map(|left| {
        let q = fr.p(if left { -hw - 0.5 } else { hw + 0.5 }, 0.0, hd - 0.8);
        (left, lay.h(q.x, q.z) - y_f)
    });
    let role = match l.var {
        HouseVariant::Town => "town.house",
        HouseVariant::Harbour => "harbour.house",
        HouseVariant::Arcade if l.annex => "harbour.house",
        HouseVariant::Arcade => "harbour.arcade",
        HouseVariant::Cyclades => "white.house",
    };
    let lot = crate::riviera::Lot { wide: l.w, deep: l.d, floors: l.floors.max(1), sunk: y_f - y_base, open: expo, annex: l.annex, stair };
    Footing { role, lot, y_f, y_base }
}

/// The front door of a house of the hill town.
#[derive(Clone, Copy, Debug)]
pub struct FrontDoor {
    /// Middle of the threshold, on the face of the wall.
    pub at: Vec3,
    /// Out of the door, on the ground plane.
    pub out: Vec2,
    pub wide: f32,
    pub floors: u32,
    /// Floor of the whole house, square metres on one storey.
    pub floor: f32,
}

/// Every front door, in the order of the houses; sheds have none.
pub fn front_doors(lay: &Layout) -> Vec<FrontDoor> {
    let plan = plan_town(lay);
    let door = |l: &HLot| {
        let f = footing(lay, &plan, l);
        let o = crate::riviera::front(f.role, l.seed, &f.lot).into_iter().find(|o| o.kind == Hole::Door)?;
        let fr = Fr::new(Vec3::new(l.c.x, 0.0, l.c.y), l.fwd);
        let x = 0.5 * (o.x[0] + o.x[1]) as f32;
        Some(FrontDoor { at: fr.p(x, f.y_f, 0.5 * l.d), out: l.fwd, wide: (o.x[1] - o.x[0]) as f32, floors: l.floors.max(1), floor: l.w * l.d })
    };
    plan.lots.iter().filter_map(door).collect()
}

/// A house from the shelf: `data/riviera.json` says which builder a kind of house comes from, this
/// says where it stands, how big it is and which of its sides are free. Plants, washing and
/// machines are hung on it afterwards.
fn build_house(sink: &mut HouseSink, lay: &Layout, plan: &TownPlan, l: &HLot) {
    let mut rng = Rng::new(l.seed);
    let fr = Fr::new(Vec3::new(l.c.x, 0.0, l.c.y), l.fwd);
    let (hw, hd) = (0.5 * l.w, 0.5 * l.d);
    let st = make_style_var(&mut rng, None, l.var);
    let is_stone = st.is_stone;
    let cyc = l.var == HouseVariant::Cyclades;
    let Footing { role, lot, y_f, y_base } = footing(lay, plan, l);
    let expo = lot.open;
    let h = crate::riviera::house(role, l.seed, &lot);
    let look = crate::riviera::Look { wall: st.wall, stone: st.stone.color, shutter: st.shutter.color, door: st.door.color, frame: st.frame.color, glass: st.glass.color, cloth: *rng.pick(&AWNINGS), tile: jitter(&mut rng, [0.95, 0.88, 0.82], 0.12, 0.05) };
    let at = fr.p(0.0, y_f, 0.0);
    let yaw = fr.z.x.atan2(fr.z.z);
    crate::riviera::raise(sink.m, &h, &look, at, yaw);
    for (k, r) in h.marks.iter().enumerate() {
        let p = r.at.as_vec3();
        let p = fr.p(p.x, y_f + p.y, p.z);
        let turn = yaw + r.yaw as f32;
        let out = Vec3::new(turn.sin(), 0.0, turn.cos());
        let s = r.size.as_vec3();
        let seed = l.seed ^ (k as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let on_ground = |p: Vec3| Vec3::new(p.x, lay.h(p.x, p.z), p.z);
        let (kind, p, size) = match r.kind {
            MarkKind::Lantern => {
                sink.lanterns.push(Instance::new(p, turn, 1.0));
                continue;
            }
            MarkKind::SillBox => (Kind::WindowBox, p, s),
            MarkKind::Balcony => (Kind::Balcony, p, Vec3::new((s.x / 1.8).clamp(0.7, 1.3), 1.0, (s.z / 0.85).min(1.0))),
            MarkKind::Step => (Kind::Balcony, p, s),
            MarkKind::Doorstep => (Kind::Doorstep, on_ground(p), Vec3::new(s.x / 0.75, 1.0, 1.0)),
            MarkKind::Terrace => (Kind::Terrace, p, s),
            MarkKind::Pergola => (Kind::PergolaTop, p, s),
            MarkKind::Climber => (Kind::Bougainvillea, p, s),
        };
        sink.life.push(Anchor::new(kind, p, out, size, seed));
    }

    // openings in world heights, for what grows between them
    struct Op {
        xa: f32,
        xb: f32,
        kind: Hole,
    }
    let ops: Vec<Op> = h.openings.iter().map(|o| Op { xa: o.x[0] as f32, xb: o.x[1] as f32, kind: o.kind }).collect();
    let ff = fr.sub(0.0, 0.0, hd, 0.0);
    let ywall = y_f + h.top as f32;
    let floors = l.floors.max(1);
    let floor_y = |k: u32| y_f + h.model.storeys[k as usize].elevation as f32;
    let m = &mut *sink.m;

    // ---------------- nature and street life: PCG anchors (townlife.rs)
    {
        let life = &mut *sink.life;
        let mut lr = Rng::new(l.seed ^ 0x11FE_5EED);
        let gnd = |f: &Fr, x: f32| {
            let q = f.p(x, 0.0, 0.12);
            lay.h(q.x, q.z)
        };
        let doors: Vec<(f32, f32)> = ops.iter().filter(|o| matches!(o.kind, Hole::Door | Hole::Shop)).map(|o| (o.xa - 0.35, o.xb + 0.35)).collect();
        // weeds, grass and the odd succulent in the joint between wall foot and paving
        let mut walls: Vec<(Fr, f32, bool)> = vec![(ff, hw, true)];
        for (k, sx) in [(0usize, -1.0f32), (1, 1.0)] {
            if expo[k] {
                walls.push((fr.sub(sx * hw, 0.0, 0.0, sx * FRAC_PI_2), hd, false));
            }
        }
        for (f, half, front) in &walls {
            let mut x = -half + 0.2;
            while x < half - 0.15 {
                if lr.f() < 0.4 && !(*front && doors.iter().any(|(a, b)| x > *a && x < *b)) {
                    let g = gnd(f, x);
                    if g > y_base + 0.05 {
                        life.push(Anchor::new(Kind::WallWeeds, f.p(x, g - 0.02, 0.0), f.z, Vec3::ONE, lr.next_u64()));
                    }
                }
                x += lr.range(0.45, 1.1);
            }
        }
        // bougainvillea trained up the front, often beside the door
        if !l.annex && lr.f() < if cyc { 0.42 } else { 0.26 } {
            let x = match ops.iter().find(|o| o.kind == Hole::Door) {
                Some(d) if lr.f() < 0.7 => {
                    if lr.f() < 0.5 { d.xa - 0.55 } else { d.xb + 0.55 }
                }
                _ => lr.range(-hw + 0.6, hw - 0.6),
            };
            let x = x.clamp(-hw + 0.4, hw - 0.4);
            let h = (ywall - y_f - 0.3).min(lr.range(3.4, 6.2)).max(2.4);
            life.push(Anchor::new(Kind::Bougainvillea, ff.p(x, gnd(&ff, x) - 0.05, 0.0), ff.z, Vec3::splat(h), lr.next_u64()));
        }
        // ivy up a side wall or a front corner (rare on fresh whitewash)
        if lr.f() < if cyc { 0.06 } else if is_stone { 0.55 } else { 0.36 } {
            // climbs from a corner where no door or window is in the way
            let (f, half, front) = if walls.len() > 1 && lr.f() < 0.7 { (walls[1].0, walls[1].1, false) } else { (ff, hw, true) };
            let x = if lr.f() < 0.5 { -half + 0.45 } else { half - 0.45 };
            let blocked = front && ops.iter().any(|o| o.xa - 0.9 < x && o.xb + 0.9 > x);
            if !blocked {
                let h = lr.range(2.2, (ywall - y_f).clamp(2.4, 7.5));
                life.push(Anchor::new(Kind::Ivy, f.p(x, gnd(&f, x) - 0.05, 0.0), f.z, Vec3::new((h * 0.4).min(1.6), h, 1.0), lr.next_u64()));
            }
        }
        // AC units on side and back walls (and the odd one on the front)
        if floors >= 2 && lr.f() < 0.42 {
            let side_wall = walls.iter().skip(1).next().map(|w| (w.0, w.1));
            let (f, half) = match side_wall {
                Some(w) => w,
                None if expo[2] => (fr.sub(0.0, 0.0, -hd, PI), hw),
                None => (ff, hw),
            };
            let x = lr.range(-half + 0.7, half - 0.7);
            let fl = 1 + (lr.next_u64() % (floors as u64 - 1).max(1)) as u32;
            let y = floor_y(fl) + if lr.f() < 0.5 { 0.25 } else { 2.0 };
            life.push(Anchor::new(Kind::AcUnit, f.p(x, y, 0.0), f.z, Vec3::ONE, lr.next_u64()));
        }
        // a big potted lemon or olive at the door of grander houses
        if !l.annex && l.w > 6.5 && lr.f() < 0.25 {
            if let Some(d) = ops.iter().find(|o| o.kind == Hole::Door) {
                let x = if lr.f() < 0.5 { d.xa - 0.75 } else { d.xb + 0.75 };
                if x.abs() < hw - 0.4 {
                    life.push(Anchor::new(Kind::BigPot, ff.p(x, gnd(&ff, x), 0.45), ff.z, Vec3::ONE, lr.next_u64()));
                }
            }
        }
        // laundry strung across the lane to the house opposite
        if !l.annex && floors >= 2 && lr.f() < 0.4 {
            let fwd3 = Vec3::new(l.fwd.x, 0.0, l.fwd.y);
            let x = lr.range(-hw + 0.6, hw - 0.6);
            let base = ff.p(x, 0.0, 0.0);
            let mut d = 1.0;
            let mut hit = None;
            while d < 8.5 {
                let q = base + fwd3 * d;
                let v = plan.grid.get(Vec2::new(q.x, q.z));
                if v >= G_LOT0 && v != l.id {
                    hit = Some((d, v));
                    break;
                }
                if v == G_BLOCK {
                    break;
                }
                d += 0.25;
            }
            if let Some((d, v)) = hit {
                let other = plan.lots.iter().find(|o| o.id == v);
                let g_far = {
                    let q = base + fwd3 * d;
                    lay.h(q.x, q.z)
                };
                let street = gnd(&ff, x).max(g_far);
                let y = (floor_y(1) + 2.25 + lr.range(-0.15, 0.25)).max(street + 4.7);
                let other_top = other.map(|o| g_far + 3.0 + o.floors.saturating_sub(1) as f32 * 2.9).unwrap_or(0.0);
                if d > 2.6 && y < ywall - 0.4 && y < other_top {
                    let a = ff.p(x, y, 0.03);
                    let b = base + fwd3 * (d - 0.12) + Vec3::Y * (y + lr.range(-0.25, 0.25));
                    life.push(Anchor::new(Kind::Laundry, a, Vec3::Z, b - a, lr.next_u64()));
                }
            }
        }
    }
}

// ============================================================================
// Church
// ============================================================================

fn build_church(c: &mut Content, lay: &Layout) {
    let t = &lay.town;
    crate::riviera::place(&mut c.opaque, &mut c.glass, "town.church", Vec3::new(t.church.x, t.plaza.y, t.church.z), t.church_yaw);
}

// ============================================================================
// Plaza: fountain, benches, cafe
// ============================================================================

/// Grindable edges of the town plaza for the skateboard
/// (`play::world::grind_rails`): the fountain's outer rim (a closed ring,
/// 3.7 m radius, 0.84 m up) and the seat edge of every stone bench, placed
/// exactly as [`build_plaza`] places them. Polylines (m, world) + radius.
pub fn plaza_grind_lines(lay: &Layout) -> Vec<(Vec<Vec3>, f32)> {
    let t = &lay.town;
    let pc = t.plaza;
    let y = pc.y;
    let p2 = v2(pc);
    let mut out = Vec::new();
    let n = 40;
    let ring: Vec<Vec3> = (0..=n).map(|k| {
        let a = TAU * k as f32 / n as f32;
        Vec3::new(pc.x + a.cos() * 3.66, y + 0.84, pc.z + a.sin() * 3.66)
    }).collect();
    out.push((ring, 0.12));
    let mut angs: Vec<f32> = t
        .radials
        .iter()
        .map(|r| {
            let q = r.iter().find(|p| v2(**p).distance(p2) > t.plaza_radius + 1.0).copied().unwrap_or(r[0]);
            let d = v2(q) - p2;
            d.y.atan2(d.x)
        })
        .collect();
    angs.sort_by(|a, b| a.total_cmp(b));
    let ch = v2(t.church) - p2;
    let ch_a = ch.y.atan2(ch.x);
    let mut sectors: Vec<(f32, f32)> = Vec::new();
    for i in 0..angs.len() {
        let a0 = angs[i];
        let mut a1 = angs[(i + 1) % angs.len()];
        if a1 <= a0 {
            a1 += TAU;
        }
        sectors.push((0.5 * (a0 + a1), a1 - a0));
    }
    let ang_dist = |a: f32, b: f32| ((a - b + PI).rem_euclid(TAU) - PI).abs();
    let mut order: Vec<usize> = (0..sectors.len()).collect();
    order.sort_by(|a, b| ang_dist(sectors[*b].0, ch_a).total_cmp(&ang_dist(sectors[*a].0, ch_a)));
    for (si, (mid, _)) in sectors.iter().enumerate() {
        if ang_dist(*mid, ch_a) < 0.45 || order.len() >= 2 && (si == order[0] || si == order[1]) {
            continue;
        }
        let dir = Vec2::new(mid.cos(), mid.sin());
        let f = Fr::new(Vec3::new(p2.x + dir.x * 11.5, 0.0, p2.y + dir.y * 11.5), -dir);
        out.push((vec![f.p(-1.0, y + 0.5, 0.0), f.p(1.0, y + 0.5, 0.0)], 0.25));
    }
    out
}

/// Sectors of the plaza between its radial streets that hold neither a cafe
/// nor the church front: (mid angle, angular width). The skate spot uses the
/// widest one.
pub fn plaza_free_sectors(lay: &Layout) -> Vec<(f32, f32)> {
    plaza_sectors(lay).0
}

/// Mid angles of the two cafe sectors (tables with umbrellas near the rim).
pub fn plaza_cafe_angles(lay: &Layout) -> Vec<f32> {
    plaza_sectors(lay).1.into_iter().map(|(mid, _)| mid).collect()
}

/// What stands about on the plaza that nothing collides with: café tables with
/// their chairs, benches and big pots. Place and how far each reaches.
pub fn plaza_furniture(lay: &Layout) -> Vec<(Vec3, f32)> {
    let t = &lay.town;
    let (free, cafes) = plaza_sectors(lay);
    let mut all = Vec::new();
    let mut put = |a: f32, r: f32, wide: f32| {
        let q = v2(t.plaza) + Vec2::new(a.cos(), a.sin()) * r;
        all.push((Vec3::new(q.x, t.plaza.y, q.y), wide));
    };
    for (mid, width) in cafes {
        (0..3).for_each(|k| put(table_angle(mid, width, k), TABLES_AT, 2.1));
        [-1.9, 1.9].map(|s| put(mid + s * (width * 0.22).min(0.25), t.plaza_radius - 1.4, 0.7));
    }
    for (mid, width) in free {
        put(mid, 11.5, 1.1);
        [-1.0, 1.0].map(|s| put(mid + s * (width * 0.2).min(0.22), t.plaza_radius - 1.2, 0.7));
    }
    all
}

/// Where somebody can sit on the plaza: place on the ground, and the way they look.
#[derive(Clone, Debug, Default)]
pub struct PlazaSeats {
    /// For each of the two cafés its tables: middle, and the chairs from there.
    pub cafes: Vec<Vec<(Vec3, Vec<(Vec3, f32)>)>>,
    /// Stone benches for two.
    pub benches: Vec<(Vec3, f32)>,
}

pub fn plaza_seats(lay: &Layout) -> PlazaSeats {
    let mut seats = PlazaSeats::default();
    let mut sector = usize::MAX;
    for (si, what) in plaza_dressing(lay) {
        match what {
            Dressing::Table(at, seed) => {
                if sector != si {
                    sector = si;
                    seats.cafes.push(Vec::new());
                }
                let chairs = crate::riviera::cafe_chairs("cafe.shaded", seed, at, table_yaw(seed));
                seats.cafes.last_mut().expect("just pushed").push((at, chairs));
            }
            Dressing::Bench(at, yaw) => seats.benches.push((at, yaw)),
            _ => {}
        }
    }
    seats
}

/// Café tables stand about this far from the middle of the plaza.
const TABLES_AT: f32 = 14.6;

/// Where table `k` of three stands in a café sector.
fn table_angle(mid: f32, width: f32, k: usize) -> f32 {
    mid + (k as f32 - 1.0) * (width * 0.22).min(0.25)
}

/// The free sectors and the two café ones: (mid angle, angular width).
fn plaza_sectors(lay: &Layout) -> (Vec<(f32, f32)>, Vec<(f32, f32)>) {
    let t = &lay.town;
    let p2 = v2(t.plaza);
    let mut angs: Vec<f32> = t
        .radials
        .iter()
        .map(|r| {
            let q = r.iter().find(|p| v2(**p).distance(p2) > t.plaza_radius + 1.0).copied().unwrap_or(r[0]);
            let d = v2(q) - p2;
            d.y.atan2(d.x)
        })
        .collect();
    angs.sort_by(|a, b| a.total_cmp(b));
    let ch = v2(t.church) - p2;
    let ch_a = ch.y.atan2(ch.x);
    let ang_dist = |a: f32, b: f32| ((a - b + PI).rem_euclid(TAU) - PI).abs();
    let mut sectors: Vec<(f32, f32)> = Vec::new();
    for i in 0..angs.len() {
        let a0 = angs[i];
        let mut a1 = angs[(i + 1) % angs.len()];
        if a1 <= a0 {
            a1 += TAU;
        }
        sectors.push((0.5 * (a0 + a1), a1 - a0));
    }
    let mut order: Vec<usize> = (0..sectors.len()).collect();
    order.sort_by(|a, b| ang_dist(sectors[*b].0, ch_a).total_cmp(&ang_dist(sectors[*a].0, ch_a)));
    let free = sectors
        .iter()
        .enumerate()
        .filter(|(si, (mid, _))| ang_dist(*mid, ch_a) >= 0.45 && !(order.len() >= 2 && (*si == order[0] || *si == order[1])))
        .map(|(_, s)| *s)
        .collect();
    let cafes = order.iter().take(2).map(|i| sectors[*i]).collect();
    (free, cafes)
}

/// One thing on the plaza.
enum Dressing {
    /// A café table under a parasol, by its seed.
    Table(Vec3, u64),
    Bench(Vec3, f32),
    Life(Anchor),
    Lamp(Instance),
}

/// All that stands about on the plaza, with the number of its sector between two streets.
fn plaza_dressing(lay: &Layout) -> Vec<(usize, Dressing)> {
    let t = &lay.town;
    let pc = t.plaza;
    let y = pc.y;
    // sectors between radial entrances
    let p2 = v2(pc);
    let mut angs: Vec<f32> = t
        .radials
        .iter()
        .map(|r| {
            let q = r.iter().find(|p| v2(**p).distance(p2) > t.plaza_radius + 1.0).copied().unwrap_or(r[0]);
            let d = v2(q) - p2;
            d.y.atan2(d.x)
        })
        .collect();
    angs.sort_by(|a, b| a.total_cmp(b));
    let ch = v2(t.church) - p2;
    let ch_a = ch.y.atan2(ch.x);
    let mut sectors: Vec<(f32, f32)> = Vec::new(); // (mid angle, width)
    for i in 0..angs.len() {
        let a0 = angs[i];
        let mut a1 = angs[(i + 1) % angs.len()];
        if a1 <= a0 {
            a1 += TAU;
        }
        sectors.push((0.5 * (a0 + a1), a1 - a0));
    }
    let ang_dist = |a: f32, b: f32| ((a - b + PI).rem_euclid(TAU) - PI).abs();
    let mut rng = Rng::new(0x9_1A2A);
    // pick the two sectors farthest from the church for the cafes
    let mut order: Vec<usize> = (0..sectors.len()).collect();
    order.sort_by(|a, b| ang_dist(sectors[*b].0, ch_a).total_cmp(&ang_dist(sectors[*a].0, ch_a)));
    let cafe_secs = [order[0], order[1]];
    let mut out = Vec::new();
    for (si, (mid, width)) in sectors.iter().enumerate() {
        if ang_dist(*mid, ch_a) < 0.45 {
            continue;
        }
        let dir = Vec2::new(mid.cos(), mid.sin());
        if cafe_secs.contains(&si) {
            // cafe: tables with umbrellas near the rim
            let n = 3;
            for k in 0..n {
                let a = table_angle(*mid, *width, k);
                let r = TABLES_AT + rng.range(-0.4, 0.4);
                let p = p2 + Vec2::new(a.cos(), a.sin()) * r;
                out.push((si, Dressing::Table(Vec3::new(p.x, y, p.y), rng.next_u64())));
            }
            // lemon trees in big pots and geraniums framing the terrace
            for s in [-1.0f32, 1.0] {
                let a = mid + s * (width * 0.22).min(0.25) * 1.9;
                let q = p2 + Vec2::new(a.cos(), a.sin()) * (t.plaza_radius - 1.4);
                out.push((si, Dressing::Life(Anchor::new(Kind::BigPot, Vec3::new(q.x, y, q.y), Vec3::new(-a.cos(), 0.0, -a.sin()), Vec3::ONE, rng.next_u64()))));
            }
        } else {
            let p = p2 + dir * 11.5;
            out.push((si, Dressing::Bench(Vec3::new(p.x, y, p.y), (-dir.x).atan2(-dir.y))));
            // potted olive / lemon trees either side of the bench, at the rim
            for s in [-1.0f32, 1.0] {
                let a = mid + s * (width * 0.2).min(0.22);
                let q = p2 + Vec2::new(a.cos(), a.sin()) * (t.plaza_radius - 1.2);
                let kind = if rng.f() < 0.5 { Kind::BigPot } else { Kind::Terrace };
                out.push((si, Dressing::Life(Anchor::new(kind, Vec3::new(q.x, y, q.y), Vec3::new(-a.cos(), 0.0, -a.sin()), Vec3::ONE, rng.next_u64()))));
            }
        }
        let la = mid + width * 0.32;
        let lp = p2 + Vec2::new(la.cos(), la.sin()) * (t.plaza_radius - 1.6);
        out.push((si, Dressing::Lamp(Instance::new(Vec3::new(lp.x, y - 0.05, lp.y), rng.range(0.0, TAU), 1.0))));
    }
    out
}

fn build_plaza(c: &mut Content, lay: &Layout, life: &mut Vec<Anchor>) {
    let t = &lay.town;
    let pc = t.plaza;
    let y = pc.y;
    let m = &mut c.opaque;
    crate::riviera::place(m, &mut c.glass, "town.fountain", Vec3::new(pc.x, y, pc.z), 0.0);

    let mut lamps = Vec::new();
    for (si, what) in plaza_dressing(lay) {
        match what {
            Dressing::Table(at, seed) => cafe_table_at(m, at, seed, true),
            Dressing::Bench(at, yaw) => crate::riviera::prop(m, "square.bench", &[], si as u64, at, yaw),
            Dressing::Life(a) => life.push(a),
            Dressing::Lamp(l) => lamps.push(l),
        }
    }
    c.instanced.push(InstancedSet { name: "town_plaza_lamp".into(), mesh: lamp_proto(), instances: lamps, casts_shadow: true, ..InstancedSet::default() });
}

/// How far a table is turned.
fn table_yaw(seed: u64) -> f32 {
    (seed >> 8) as f32 % TAU
}

/// A café table with its chairs (and a parasol).
pub(crate) fn cafe_table_at(m: &mut Mesh, p: Vec3, seed: u64, umbrella: bool) {
    let role = if umbrella { "cafe.shaded" } else { "cafe.table" };
    crate::riviera::prop(m, role, &[], seed, p, table_yaw(seed));
}

// ============================================================================
// Town wall, towers, gatehouses
// ============================================================================

/// Clear of the wall line on both sides of a gate, metres along the wall.
const GATE_CUT: f32 = 4.7;

/// The wall round the town: bays of about seven metres from tower to tower, a gatehouse where a
/// road comes in. The ground inside and outside sets the height of every part.
fn build_wall(m: &mut Mesh, lay: &Layout, plan: &TownPlan, active: &CheckActive<'_>) -> Result<(), String> {
    let t = &lay.town;
    let p2 = v2(t.plaza);
    let line = Street::new(t.wall.iter().map(|p| v2(*p)).collect(), 0.0, true);
    let total = line.len();
    let away = |a: f32, b: f32| (a - b + total * 0.5).rem_euclid(total) - total * 0.5;
    let mut rng = Rng::new(0x3A11);
    let gates: Vec<f32> = plan
        .gates
        .iter()
        .map(|(g, _)| {
            let n = 2000;
            let far = |i: &i32| line.at(total * *i as f32 / n as f32).0.distance(*g);
            total * (0..n).min_by(|a, b| far(a).total_cmp(&far(b))).unwrap_or(0) as f32 / n as f32
        })
        .collect();
    let out_at = |s: f32| {
        let c = line.at(s).0;
        let tg = (line.at(s + 1.0).0 - line.at(s - 1.0).0).normalize();
        let n = Vec2::new(-tg.y, tg.x);
        (c, if n.dot(c - p2) < 0.0 { -n } else { n })
    };
    // lowest and highest ground on a patch
    let ground = |ps: &mut dyn Iterator<Item = Vec2>| ps.map(|p| lay.h(p.x, p.y)).fold((f32::MAX, f32::MIN), |a, h| (a.0.min(h), a.1.max(h)));
    // whole hand's breadths, so that alike parts are grown once
    let step = |v: f32| (v * 5.0).ceil() / 5.0;

    let towers: Vec<f32> = (0..(total / 52.0).round() as usize)
        .map(|k| {
            let mut s = total * (k as f32 + 0.35) / (total / 52.0).round();
            for _ in 0..6 {
                if let Some(g) = gates.iter().find(|g| away(s, **g).abs() < 16.0) {
                    s = (g + if away(s, *g) >= 0.0 { 16.5 } else { -16.5 }).rem_euclid(total);
                }
            }
            s
        })
        .collect();

    // where a run of bays starts and ends
    let mut stops: Vec<(f32, f32)> = towers.iter().map(|s| (*s, 0.0)).chain(gates.iter().map(|s| (*s, GATE_CUT))).collect();
    stops.sort_by(|a, b| a.0.total_cmp(&b.0));
    // Keep the exact sequence of random draws and fitted heights, then bake
    // the individually seeded sections in small groups. They are unique to
    // this wall, so they need not remain in the shared prototype cache.
    let mut sections = Vec::new();
    let mut tops: Vec<(f32, f32)> = Vec::new();
    for i in 0..stops.len() {
        let (a, b) = (stops[i], stops[(i + 1) % stops.len()]);
        let from = a.0 + a.1;
        let long = (b.0 - a.0).rem_euclid(total) - a.1 - b.1;
        if long < 2.0 {
            continue;
        }
        let n = (long / 7.0).round().max(1.0) as usize;
        for k in 0..n {
            let s = [k, k + 1].map(|k| from + long * k as f32 / n as f32);
            let (p, q) = (line.at(s[0]).0, line.at(s[1]).0);
            let mid = (p + q) * 0.5;
            let mut out = Vec2::new(-(q - p).y, (q - p).x).normalize();
            if out.dot(mid - p2) < 0.0 {
                out = -out;
            }
            let row = |d: f32| (0..=6).map(move |i| p.lerp(q, i as f32 / 6.0) + out * d);
            let (low, high) = ground(&mut row(-1.6).chain(row(0.0)));
            let field = ground(&mut row(1.2).chain(row(2.6)).chain(row(4.0))).0;
            // the walk steps down with the hill, half a metre at a time
            let top = ((high + 8.6) * 2.0).round() * 0.5;
            tops.push(((s[0] + s[1]) * 0.5, top));
            let own = [("long", p.distance(q)), ("high", top - high), ("drop", step((high - field).max(0.0))), ("sunk", step(high - low + 1.2)), ("seed", rng.f() * 4.0)];
            sections.push(("town.wall", own.to_vec(), Vec3::new(mid.x, high, mid.y), out.x.atan2(out.y)));
        }
    }
    let top_at = |s: f32| tops.iter().min_by(|a, b| away(a.0, s).abs().total_cmp(&away(b.0, s).abs())).map_or(0.0, |t| t.1);
    for (k, s) in towers.iter().enumerate() {
        let (c, n) = out_at(*s);
        let c = c + n * 1.7;
        let (low, high) = ground(&mut (0..12).map(|j| c + Vec2::from_angle(j as f32 / 12.0 * TAU) * 5.2));
        let round = k % 2 == 0;
        let top = top_at(*s) + 3.0 + rng.range(0.0, 1.2);
        let own = [
            ("sides", if round { 12.0 } else { 4.0 }),
            ("radius", if round { 4.2 } else { 3.7 }),
            ("roof", f32::from(rng.f() < 0.4)),
            ("high", top - high),
            ("drop", step(high - low)),
            ("sunk", 1.4),
            ("seed", k as f32),
        ];
        sections.push(("town.tower", own.to_vec(), Vec3::new(c.x, high, c.y), n.x.atan2(n.y)));
    }
    for ((g, dir), s) in plan.gates.iter().zip(&gates) {
        let f = Fr::new(Vec3::new(g.x, 0.0, g.y), *dir);
        let y = lay.h(g.x, g.y);
        let low = ground(&mut [(-6.4, -5.2), (6.4, -5.2), (6.4, 5.2), (-6.4, 5.2), (0.0, 5.2)].iter().map(|(x, z)| { let q = f.p(*x, 0.0, *z); Vec2::new(q.x, q.z) })).0;
        let own = [("high", (top_at(*s) + 2.8 - y).max(12.0)), ("drop", step((y - low).max(0.0))), ("sunk", 1.5)];
        sections.push(("town.gate", own.to_vec(), Vec3::new(g.x, y, g.y), dir.x.atan2(dir.y)));
    }
    let mut water = Mesh::new();
    cook_batches(&sections, active,
        |(role, own, _, _)| crate::riviera::fresh(role, own),
        |(_, own, at, yaw), part| {
            crate::riviera::place_prepared(m, &mut water, &part, own, *at, *yaw);
        },
    )
}

// ============================================================================
// Lamps
// ============================================================================

fn lamp_proto() -> Mesh {
    crate::riviera::ready("street.lamp").solid.clone()
}

fn wall_lantern_proto() -> Mesh {
    crate::riviera::ready("wall.lamp").solid.clone()
}

fn street_lamps(lay: &Layout, plan: &TownPlan) -> Vec<Instance> {
    let t = &lay.town;
    let p2 = v2(t.plaza);
    let mut out = Vec::new();
    let mut rng = Rng::new(0x1A_4D);
    // radials are streets[1..=n_radials]
    let nr = t.radials.len();
    for (ri, st) in plan.streets.iter().skip(1).take(nr).enumerate() {
        let mut s = 9.0 + rng.range(0.0, 3.0);
        let mut side = if ri % 2 == 0 { 1.0 } else { -1.0 };
        while s < st.len() {
            let (p, tg) = st.at(s);
            let nrm = Vec2::new(-tg.y, tg.x) * side;
            let q = p + nrm * (st.hw - 0.35);
            let d = q - p2;
            let rw = wall_radius(&plan.wall_r, d.y.atan2(d.x));
            let near_ring = plan.streets.iter().skip(1 + nr).any(|r| {
                let n = r.pts.len();
                (0..n).any(|i| seg_dist(q, r.pts[i], r.pts[(i + 1) % n]) < r.hw + 3.0)
            });
            if d.length() < rw - 7.0 && !near_ring && d.length() > t.plaza_radius + 3.0 {
                out.push(Instance::new(Vec3::new(q.x, lay.h(q.x, q.y) - 0.05, q.y), rng.range(0.0, TAU), 1.0));
                side = -side;
                s += 25.0;
            } else {
                s += 2.0;
            }
        }
    }
    out
}

// ============================================================================
// Entry point
// ============================================================================

// Bound simultaneous house and wall models, lighting scratch and finished meshes.
// Rayon shares workers with the inner bakes rather than starting a pool per lot.
const COOK_BATCH: usize = 6;

fn cook_batches<T: Sync, B: Send>(
    items: &[T],
    active: &CheckActive<'_>,
    cook: impl Fn(&T) -> B + Sync,
    mut place: impl FnMut(&T, B),
) -> Result<(), String> {
    for group in items.chunks(COOK_BATCH) {
        active()?;
        // Skip queued work on close. Collect in input order and join every
        // in-flight bake before placing any geometry or returning an error.
        let made: Vec<_> = group.par_iter().map(|item| active().map(|()| cook(item))).collect();
        active()?;
        for (item, result) in group.iter().zip(made) {
            place(item, result?);
        }
    }
    Ok(())
}

#[derive(Default)]
struct Houses {
    mesh: Mesh,
    lanterns: Vec<Instance>,
    life: Vec<Anchor>,
    roofs: Vec<crate::rooftile::RoofFace>,
}

impl Houses {
    fn build(lay: &Layout, plan: &TownPlan, lots: &[HLot], active: &CheckActive<'_>) -> Result<Self, String> {
        let mut out = Self::default();
        cook_batches(lots, active, |lot| {
            let mut house = Self::default();
            let mut sink = HouseSink { m: &mut house.mesh, lanterns: &mut house.lanterns, life: &mut house.life };
            house.roofs = crate::rooftile::collect(|| build_house(&mut sink, lay, plan, lot)).1;
            house
        }, |_, h| {
            // Positions and normals are already in world space. Only
            // indices change. Preserve the order for tiles and town life.
            let base = out.mesh.vertices.len() as u32;
            out.mesh.vertices.extend(h.mesh.vertices);
            out.mesh.indices.extend(h.mesh.indices.into_iter().map(|i| i + base));
            out.life.extend(h.life);
            out.lanterns.extend(h.lanterns);
            out.roofs.extend(h.roofs);
        })?;
        Ok(out)
    }
}

pub fn build(lay: &Layout) -> Content {
    build_checked(lay, &|| Ok(())).expect("unconditional town build")
}

pub(crate) fn build_checked(lay: &Layout, active: &CheckActive<'_>) -> Result<Content, String> {
    active()?;
    let plan = plan_town(lay);
    let Houses { mesh, lanterns, mut life, mut roofs } = Houses::build(lay, &plan, &plan.lots, active)?;
    active()?;
    let mut c = Content { opaque: mesh, ..Default::default() };
    let ((), church) = crate::rooftile::collect(|| build_church(&mut c, lay));
    roofs.extend(church);
    active()?;
    c.instanced.extend(crate::rooftile::tile_sets(&roofs));
    active()?;
    build_plaza(&mut c, lay, &mut life);
    active()?;
    build_wall(&mut c.opaque, lay, &plan, active)?;
    active()?;
    let lamps = street_lamps(lay, &plan);
    c.instanced.push(InstancedSet { name: "town_street_lamp".into(), mesh: lamp_proto(), instances: lamps, casts_shadow: true, ..InstancedSet::default() });
    c.instanced.push(InstancedSet { name: "town_wall_lantern".into(), mesh: wall_lantern_proto(), instances: lanterns, casts_shadow: false, ..InstancedSet::default() });
    courtyards(lay, &plan, &mut life);
    active()?;
    let sets = crate::townlife::populate(&life, &mut c.opaque);
    c.instanced.extend(sets);
    Ok(c)
}

/// The chapel of a role with its door towards `fwd`, on level ground over the highest point of its
/// plot. Gives its outline and how deep its walls go, for whoever flattens the land there.
#[must_use]
pub fn chapel(m: &mut Mesh, lay: &Layout, c: Vec2, fwd: Vec2, role: &str) -> (Vec<Vec2>, f32) {
    let (hw, hd) = (2.9f32, 4.6f32);
    let fr = Fr::new(Vec3::new(c.x, 0.0, c.y), fwd);
    let mut low = f32::MAX;
    let mut high = f32::MIN;
    for (sx, sz) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0), (0.0, 0.0), (0.0, 1.2)] {
        let q = fr.p(sx * hw, 0.0, sz * hd);
        let g = lay.h(q.x, q.z);
        low = low.min(g);
        high = high.max(g);
    }
    crate::riviera::place(m, &mut Mesh::new(), role, Vec3::new(c.x, high + 0.25, c.y), fwd.x.atan2(fwd.y));
    let round = 1.75;
    let pts = [(-hw, -hd - round), (hw, -hd - round), (hw, hd), (-hw, hd)].iter().map(|(x, z)| v2(fr.p(*x, 0.0, *z))).collect();
    (pts, low - 0.5)
}

/// One house of another district (harbour front, island village) built with
/// the town's house builder.
#[derive(Clone, Copy, Debug)]
pub struct DistrictLot {
    pub c: Vec2,
    /// Unit facing (street side).
    pub fwd: Vec2,
    pub w: f32,
    pub d: f32,
    pub floors: u32,
    pub seed: u64,
    pub var: HouseVariant,
}

/// Built district houses: geometry, PCG dressing anchors and the collision
/// footprints (corners, foundation bottom) for the play world.
#[derive(Debug)]
pub struct District {
    pub content: Content,
    pub life: Vec<Anchor>,
    pub foundations: Vec<(Vec<Vec2>, f32)>,
}

/// Build houses on given lots (lanes keep the exposure / laundry logic honest).
pub fn build_district(lay: &Layout, lots: &[DistrictLot], lanes: &[(Vec<Vec2>, f32)]) -> District {
    build_district_checked(lay, lots, lanes, &|| Ok(())).expect("unconditional district build")
}

pub(crate) fn build_district_checked(lay: &Layout, lots: &[DistrictLot], lanes: &[(Vec<Vec2>, f32)], active: &CheckActive<'_>) -> Result<District, String> {
    active()?;
    let mut lo = Vec2::splat(f32::MAX);
    let mut hi = Vec2::splat(f32::MIN);
    for l in lots {
        lo = lo.min(l.c);
        hi = hi.max(l.c);
    }
    let centre = (lo + hi) * 0.5;
    let half = ((hi - lo).max_element() * 0.5 + 20.0).max(20.0);
    let mut grid = OccGrid::new(centre, half, 0.5);
    for (pts, hw) in lanes {
        for w in pts.windows(2) {
            grid.stamp_capsule(w[0], w[1], *hw, G_STREET);
        }
    }
    let hlots: Vec<HLot> = lots
        .iter()
        .enumerate()
        .map(|(k, l)| HLot { c: l.c, fwd: l.fwd.normalize_or(Vec2::Y), w: l.w, d: l.d, floors: l.floors, seed: l.seed, id: G_LOT0 + k as u32, r: 100.0, annex: false, var: l.var })
        .collect();
    for l in &hlots {
        grid.stamp(l.c, l.fwd, l.w, l.d, l.id, true);
    }
    let plan = TownPlan { lots: hlots, grid, streets: Vec::new(), gates: Vec::new(), wall_r: Vec::new() };
    let Houses { mesh, lanterns, life, roofs } = Houses::build(lay, &plan, &plan.lots, active)?;
    active()?;
    let mut c = Content { opaque: mesh, ..Default::default() };
    c.instanced.extend(crate::rooftile::tile_sets(&roofs));
    active()?;
    if !lanterns.is_empty() {
        c.instanced.push(InstancedSet { name: "district_wall_lantern".into(), mesh: wall_lantern_proto(), instances: lanterns, casts_shadow: false, ..InstancedSet::default() });
    }
    let foundations = plan
        .lots
        .iter()
        .map(|l| {
            let fr = Fr::new(Vec3::new(l.c.x, 0.0, l.c.y), l.fwd);
            let (hw, hd) = (0.5 * l.w, 0.5 * l.d);
            let mut gmin = f32::MAX;
            for (sx, sz) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0), (0.0, 0.0)] {
                let q = fr.p(sx * hw, 0.0, sz * hd);
                gmin = gmin.min(lay.h(q.x, q.z));
            }
            // arcades stay walkable: the solid stops at the shop fronts
            let zf = if l.var == HouseVariant::Arcade { hd - 2.6 } else { hd };
            let pts = [(-hw, -hd), (hw, -hd), (hw, zf), (-hw, zf)].iter().map(|(x, z)| v2(fr.p(*x, 0.0, *z))).collect();
            (pts, gmin - 0.45)
        })
        .collect();
    Ok(District { content: c, life, foundations })
}

/// Olive trees in the larger open spots between houses (courtyards, little
/// squares off the lanes): free occupancy cells away from streets and walls.
fn courtyards(lay: &Layout, plan: &TownPlan, life: &mut Vec<Anchor>) {
    let g = &plan.grid;
    let p2 = Vec2::new(lay.town.plaza.x, lay.town.plaza.z);
    let mut taken: Vec<Vec2> = Vec::new();
    let step = 3;
    for j in (0..g.n).step_by(step) {
        for i in (0..g.n).step_by(step) {
            let c = g.center(i, j);
            let r = c.distance(p2);
            if r < lay.town.plaza_radius + 4.0 || r > lay.town.radius - WALL_MARGIN - 2.0 {
                continue;
            }
            // a 4.5 m clear disc of free cells, near (but not on) a house
            let mut clear = true;
            let mut near_house = false;
            for (dx, dy) in [(0.0, 0.0), (2.2, 0.0), (-2.2, 0.0), (0.0, 2.2), (0.0, -2.2), (1.6, 1.6), (-1.6, 1.6), (1.6, -1.6), (-1.6, -1.6)] {
                if g.get(c + Vec2::new(dx, dy)) != G_FREE {
                    clear = false;
                    break;
                }
            }
            if !clear {
                continue;
            }
            for (dx, dy) in [(4.0, 0.0), (-4.0, 0.0), (0.0, 4.0), (0.0, -4.0)] {
                if g.get(c + Vec2::new(dx, dy)) >= G_LOT0 {
                    near_house = true;
                }
            }
            if !near_house || taken.iter().any(|t| t.distance(c) < 9.0) {
                continue;
            }
            let h = (((c.x * 12.9898 + c.y * 78.233).sin() * 43758.547).fract()).abs();
            if h > 0.55 {
                continue;
            }
            taken.push(c);
            let y = lay.h(c.x, c.y);
            life.push(Anchor::new(Kind::Courtyard, Vec3::new(c.x, y - 0.05, c.y), Vec3::new(h - 0.5, 0.0, 1.0), Vec3::ONE, (h * 1e6) as u64));
        }
    }
}

/// Number of planned houses (main lots, annexes) — for diagnostics.
pub fn house_counts(lay: &Layout) -> (usize, usize) {
    let plan = plan_town(lay);
    let a = plan.lots.iter().filter(|l| l.annex).count();
    (plan.lots.len() - a, a)
}

/// Gameplay collision box of one planned town house.
#[derive(Clone, Copy, Debug)]
pub struct HouseFootprint {
    pub center: Vec2,
    /// Unit facing (street side) in xz; the house's depth runs along it.
    pub fwd: Vec2,
    pub half_w: f32,
    pub half_d: f32,
    /// Lowest ground under the footprint.
    pub bottom: f32,
    /// Top of the walls (the roof ridge rises roughly 2-3 m above).
    pub eave: f32,
}

/// Footprints of every planned house (main lots and annexes) for the play
/// world's collision. Heights follow `build_house`'s storey rules with the
/// mean floor heights, so the eave is within ~0.5 m of the built one.
pub fn house_footprints(lay: &Layout) -> Vec<HouseFootprint> {
    let plan = plan_town(lay);
    plan.lots
        .iter()
        .map(|l| {
            let fr = Fr::new(Vec3::new(l.c.x, 0.0, l.c.y), l.fwd);
            let (hw, hd) = (0.5 * l.w, 0.5 * l.d);
            let mut gmin = f32::MAX;
            let mut gmax = f32::MIN;
            for (sx, sz) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0), (0.0, 0.0), (0.0, 1.1)] {
                let q = fr.p(sx * hw, 0.0, sz * hd);
                let g = lay.h(q.x, q.z);
                gmin = gmin.min(g);
                gmax = gmax.max(g);
            }
            let y_f = if l.annex { lay.h(l.c.x, l.c.y) + 0.1 } else { gmax + 0.12 };
            let shop = !l.annex && l.r < 60.0;
            let gf_h = if shop { 3.55 } else { 3.1 };
            let floors = l.floors.max(1);
            let eave = y_f + gf_h + (floors - 1) as f32 * 3.02 + 0.35;
            HouseFootprint { center: l.c, fwd: l.fwd, half_w: hw, half_d: hd, bottom: gmin - 0.4, eave }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_math::Mat4;
    use std::sync::OnceLock;

    fn lay() -> &'static Layout {
        static L: OnceLock<Layout> = OnceLock::new();
        L.get_or_init(Layout::new)
    }
    fn content() -> &'static Content {
        static C: OnceLock<Content> = OnceLock::new();
        C.get_or_init(|| build(lay()))
    }

    #[test]
    fn closing_after_one_house_batch_skips_all_later_lots() {
        use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
        let finished = AtomicUsize::new(0);
        let active = || {
            if finished.load(Relaxed) >= COOK_BATCH { Err("closed".to_owned()) } else { Ok(()) }
        };
        let result = cook_batches(&[(); COOK_BATCH * 3], &active, |_| {
            finished.fetch_add(1, Relaxed);
        }, |_, _| panic!("cancelled batch was placed"));
        assert_eq!(result.err().as_deref(), Some("closed"));
        assert_eq!(finished.load(Relaxed), COOK_BATCH);
    }

    #[test]
    fn batched_houses_match_sequential_geometry_roofs_and_dressing() {
        let lay = lay();
        let plan = plan_town(lay);
        let lots = &plan.lots[..COOK_BATCH + 1];
        let group = Houses::build(lay, &plan, lots, &|| Ok(())).unwrap();
        let mut direct = Houses::default();
        let mut sink = HouseSink { m: &mut direct.mesh, lanterns: &mut direct.lanterns, life: &mut direct.life };
        direct.roofs = crate::rooftile::collect(|| {
            for house in lots {
                build_house(&mut sink, lay, &plan, house);
            }
        }).1;
        assert!(!direct.mesh.indices.is_empty());
        assert!(group.mesh.indices == direct.mesh.indices);
        assert!(bytemuck::cast_slice::<_, u8>(&group.mesh.vertices) == bytemuck::cast_slice::<_, u8>(&direct.mesh.vertices));
        assert_eq!(format!("{:?}", group.lanterns), format!("{:?}", direct.lanterns));
        assert_eq!(format!("{:?}", group.life), format!("{:?}", direct.life));
        assert_eq!(format!("{:?}", group.roofs), format!("{:?}", direct.roofs));
    }

    /// A front door is where the house itself has it, on ground somebody can stand on.
    #[test]
    fn front_doors_are_where_the_houses_have_them() {
        let lay = lay();
        let plan = plan_town(lay);
        let doors = front_doors(lay);
        let homes: Vec<&HLot> = plan.lots.iter().filter(|l| !l.annex).collect();
        assert!(doors.len() * 100 > homes.len() * 95, "{} doors for {} houses", doors.len(), homes.len());
        for l in homes.iter().step_by(23) {
            let f = footing(lay, &plan, l);
            let whole = crate::riviera::house(f.role, l.seed, &f.lot);
            assert_eq!(whole.openings, crate::riviera::front(f.role, l.seed, &f.lot));
        }
        // On a steep plot steps lead up to the door.
        let level = |d: &&FrontDoor| {
            let q = d.at + 0.8 * Vec3::new(d.out.x, 0.0, d.out.y);
            (lay.h(q.x, q.z) - d.at.y).abs() < 0.9
        };
        let n = doors.iter().filter(level).count();
        assert!(n * 10 > doors.len() * 8, "{n} of {} doors are at the street", doors.len());
    }

    /// Trees count at their furthest step: few are near at once, and `trees` budgets every step.
    fn total_tris(c: &Content) -> usize {
        let of = |s: &crate::mesh::InstancedSet| s.far.last().map_or(&s.mesh, |f| &f.1).triangle_count() * s.instances.len();
        c.opaque.triangle_count()
            + c.glass.triangle_count()
            + c.instanced.iter().filter(|s| !near_only(&s.name)).map(of).sum::<usize>()
    }

    /// Sets that only draw within a few tens of metres (modelled roof tiles,
    /// ivy leaves): budgeted separately, never all on screen at once.
    fn near_only(name: &str) -> bool {
        name.ends_with("_near") || name.contains("ivy_leaf")
    }

    #[test]
    fn town_budget_and_counts() {
        let c = content();
        let (h, a) = house_counts(lay());
        let tot = total_tris(c);
        println!("houses {h} annexes {a} opaque {} glass {} total {tot}", c.opaque.triangle_count(), c.glass.triangle_count());
        for s in &c.instanced {
            println!("  {} : {} x {} tris", s.name, s.instances.len(), s.mesh.triangle_count());
        }
        assert!(h >= 250, "too few houses: {h}");
        // instanced dressing (PCG plants and props) is frustum / distance culled per view
        // Every house is a full riviera house (about 20k triangles near); the cluster DAG draws
        // it simpler with distance, so this only guards memory: visbuf holds 2^24 vertices.
        assert!(tot <= 9_000_000, "over budget: {tot}");
        let near: usize = c.instanced.iter().filter(|s| near_only(&s.name)).map(|s| s.instances.len()).sum();
        assert!(near <= 120_000, "too many near-only instances: {near}");
    }

    #[test]
    fn town_geometry_sane() {
        let c = content();
        let l = lay();
        let p = l.town.plaza;
        for v in c.opaque.vertices.iter().chain(c.glass.vertices.iter()) {
            let q = Vec3::from(v.pos);
            assert!(q.is_finite() && Vec3::from(v.normal).is_finite());
            assert!(v2(q).distance(v2(p)) < l.town.radius + 25.0, "vertex outside the town: {q:?}");
            assert!(q.y > 0.0 && q.y < p.y + 45.0);
            assert!((0.0..=1.0).contains(&v.ao));
        }
        for i in c.opaque.indices.iter() {
            assert!((*i as usize) < c.opaque.vertices.len());
        }
    }

    #[test]
    fn lots_do_not_float_or_hit_streets() {
        let l = lay();
        let plan = plan_town(l);
        for lot in &plan.lots {
            let side = Vec2::new(lot.fwd.y, -lot.fwd.x);
            for (sx, sz) in [(-1.0f32, -1.0f32), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                let q = lot.c + side * (sx * 0.5 * (lot.w - 0.3)) + lot.fwd * (sz * 0.5 * (lot.d - 0.3));
                // never on a radial street
                for r in &l.town.radials {
                    for w in r.windows(2) {
                        let dd = seg_dist(q, v2(w[0]), v2(w[1]));
                        assert!(dd > RADIAL_HW - 0.25, "lot corner in street {dd} annex {} lot {:?}", lot.annex, lot);
                    }
                }
            }
        }
    }

    // ---------- tiny CPU preview renderer (TOWN_PREVIEW=1) ----------
    fn base_col(mat_id: u32) -> [f32; 3] {
        match mat_id {
            mat::PLASTER => [0.9, 0.9, 0.9],
            mat::ROOF_TILE => [0.72, 0.32, 0.18],
            mat::STONE_BLOCK => [0.8, 0.76, 0.68],
            mat::WOOD_PLANK => [0.45, 0.35, 0.25],
            mat::WOOD_PAINT => [1.0, 1.0, 1.0],
            mat::METAL => [0.6, 0.6, 0.6],
            mat::GLASS_DARK => [0.06, 0.08, 0.1],
            mat::EMISSIVE => [1.0, 1.0, 1.0],
            mat::COPPER => [0.3, 0.6, 0.5],
            mat::FABRIC => [1.0, 1.0, 1.0],
            mat::GLASS_CLEAR => [0.3, 0.5, 0.6],
            _ => [1.0, 0.0, 1.0],
        }
    }

    struct Tri {
        p: [Vec3; 3],
        c: [[f32; 3]; 3],
    }

    fn shade(v: &crate::mesh::Vertex, n: Vec3) -> [f32; 3] {
        let sun = Vec3::new(-0.45, 0.75, -0.35).normalize();
        let b = base_col(v.mat);
        let d = n.dot(sun).max(0.0);
        let k = if v.mat == mat::EMISSIVE { 1.0 } else { (0.35 + 0.9 * d) * v.ao };
        [b[0] * v.color[0] * k, b[1] * v.color[1] * k, b[2] * v.color[2] * k]
    }

    fn collect(c: &Content, l: &Layout) -> Vec<Tri> {
        let mut out = Vec::new();
        let push_mesh = |m: &Mesh, xf: Mat4, out: &mut Vec<Tri>| {
            for t in m.indices.chunks_exact(3) {
                let vs = [&m.vertices[t[0] as usize], &m.vertices[t[1] as usize], &m.vertices[t[2] as usize]];
                let p = vs.map(|v| xf.transform_point3(Vec3::from(v.pos)));
                let c = vs.map(|v| shade(v, xf.transform_vector3(Vec3::from(v.normal)).normalize_or_zero()));
                out.push(Tri { p, c });
            }
        };
        push_mesh(&c.opaque, Mat4::IDENTITY, &mut out);
        push_mesh(&c.glass, Mat4::IDENTITY, &mut out);
        for s in &c.instanced {
            for i in &s.instances {
                push_mesh(&s.mesh, i.matrix(), &mut out);
            }
        }
        // terrain patch
        let p = l.town.plaza;
        let r = l.town.radius + 60.0;
        let step = 1.0;
        let n = (2.0 * r / step) as i32;
        let sun = Vec3::new(-0.45, 0.75, -0.35).normalize();
        let col = |x: f32, z: f32| {
            let m = l.masks(x, z);
            let nn = l.normal(x, z);
            let g = if m.paved > 0.5 { [0.62, 0.58, 0.52] } else if nn.y < 0.7 { [0.4, 0.38, 0.35] } else { [0.36, 0.42, 0.22] };
            let k = 0.35 + 0.9 * nn.dot(sun).max(0.0);
            [g[0] * k, g[1] * k, g[2] * k]
        };
        for j in 0..n {
            for i in 0..n {
                let x0 = p.x - r + i as f32 * step;
                let z0 = p.z - r + j as f32 * step;
                let q = |x: f32, z: f32| Vec3::new(x, l.h(x, z), z);
                let a = q(x0, z0);
                let b = q(x0 + step, z0);
                let cc = q(x0 + step, z0 + step);
                let d = q(x0, z0 + step);
                let ca = col(a.x, a.z);
                out.push(Tri { p: [a, d, cc], c: [ca; 3] });
                out.push(Tri { p: [a, cc, b], c: [ca; 3] });
            }
        }
        out
    }

    #[allow(deprecated)]
    fn render(tris: &[Tri], eye: Vec3, target: Vec3, fov: f32, w: usize, h: usize, path: &str) {
        let view = Mat4::look_at_rh(eye, target, Vec3::Y);
        let proj = Mat4::perspective_rh(fov, w as f32 / h as f32, 0.5, 2000.0);
        let vp = proj * view;
        let mut zb = vec![f32::MAX; w * h];
        let mut cb = vec![[0.55f32, 0.7, 0.9]; w * h];
        for t in tris {
            let mut s = [Vec3::ZERO; 3];
            let mut ok = true;
            for k in 0..3 {
                let c = vp * t.p[k].extend(1.0);
                if c.w < 0.5 {
                    ok = false;
                    break;
                }
                let n = c.truncate() / c.w;
                s[k] = Vec3::new((n.x * 0.5 + 0.5) * w as f32, (1.0 - (n.y * 0.5 + 0.5)) * h as f32, 1.0 / c.w);
            }
            if !ok {
                continue;
            }
            let area = (s[1].x - s[0].x) * (s[2].y - s[0].y) - (s[2].x - s[0].x) * (s[1].y - s[0].y);
            if area.abs() < 1e-9 {
                continue;
            }
            let minx = s.iter().map(|v| v.x).fold(f32::MAX, f32::min).max(0.0) as usize;
            let maxx = (s.iter().map(|v| v.x).fold(f32::MIN, f32::max).min(w as f32 - 1.0)).max(0.0) as usize;
            let miny = s.iter().map(|v| v.y).fold(f32::MAX, f32::min).max(0.0) as usize;
            let maxy = (s.iter().map(|v| v.y).fold(f32::MIN, f32::max).min(h as f32 - 1.0)).max(0.0) as usize;
            if minx > maxx || miny > maxy || maxx - minx > w || maxy - miny > h {
                continue;
            }
            for y in miny..=maxy {
                for x in minx..=maxx {
                    let px = x as f32 + 0.5;
                    let py = y as f32 + 0.5;
                    let w0 = ((s[1].x - px) * (s[2].y - py) - (s[2].x - px) * (s[1].y - py)) / area;
                    let w1 = ((s[2].x - px) * (s[0].y - py) - (s[0].x - px) * (s[2].y - py)) / area;
                    let w2 = 1.0 - w0 - w1;
                    if w0 < 0.0 || w1 < 0.0 || w2 < 0.0 {
                        continue;
                    }
                    let z = 1.0 / (w0 * s[0].z + w1 * s[1].z + w2 * s[2].z);
                    let k = y * w + x;
                    if z < zb[k] {
                        zb[k] = z;
                        let mut c = [0.0; 3];
                        for i in 0..3 {
                            c[i] = w0 * t.c[0][i] + w1 * t.c[1][i] + w2 * t.c[2][i];
                        }
                        cb[k] = c;
                    }
                }
            }
        }
        let mut img = image::RgbImage::new(w as u32, h as u32);
        for (k, c) in cb.iter().enumerate() {
            let f = |v: f32| (v.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0) as u8;
            img.put_pixel((k % w) as u32, (k / w) as u32, image::Rgb([f(c[0]), f(c[1]), f(c[2])]));
        }
        img.save(path).expect("save");
    }

    #[test]
    fn town_preview() {
        if std::env::var("TOWN_PREVIEW").is_err() {
            return;
        }
        let l = lay();
        let tris = collect(content(), l);
        let p = l.town.plaza;
        render(&tris, p + Vec3::new(60.0, 230.0, 160.0), p, 0.9, 1400, 900, "/tmp/town_aerial.png");
        render(&tris, p + Vec3::new(0.5, 330.0, 0.5), p, 0.75, 1200, 1200, "/tmp/town_top.png");
        // street level on a radial, looking toward the plaza
        let r = &l.town.radials[4];
        let e = r[10] + Vec3::new(0.0, 1.7, 0.0);
        render(&tris, e, r[3] + Vec3::new(0.0, 3.0, 0.0), 1.1, 1200, 800, "/tmp/town_street.png");
        let c = l.town.church;
        render(&tris, p + (p - c).normalize() * 12.0 + Vec3::new(0.0, 3.0, 0.0), c + Vec3::new(0.0, 12.0, 0.0), 1.1, 1200, 800, "/tmp/town_church.png");
        let cf = church_frame(l);
        let y0 = l.town.plaza.y;
        render(&tris, cf.p(-25.0, y0 + 14.0, 22.0), cf.p(0.0, y0 + 10.0, -2.0), 1.0, 1200, 800, "/tmp/town_church2.png");
        render(&tris, cf.p(0.0, y0 + 9.0, 20.0), cf.p(0.0, y0 + 10.0, 9.0), 0.8, 800, 600, "/tmp/town_rose.png");
        {
            let mut cc = Content::default();
            build_church(&mut cc, l);
            let t2 = collect(&cc, l);
            render(&t2, cf.p(-30.0, y0 + 20.0, 25.0), cf.p(0.0, y0 + 10.0, -2.0), 1.0, 1000, 700, "/tmp/church_only.png");
            render(&t2, cf.p(30.0, y0 + 25.0, -30.0), cf.p(0.0, y0 + 10.0, -2.0), 1.0, 1000, 700, "/tmp/church_back.png");
        }
        let rg = &l.town.rings[1];
        render(&tris, rg[5] + Vec3::new(0.0, 1.7, 0.0), rg[9] + Vec3::new(0.0, 2.5, 0.0), 1.1, 1200, 800, "/tmp/town_ring.png");
        render(&tris, rg[20] + Vec3::new(0.0, 25.0, 0.0), rg[27] + Vec3::new(0.0, 5.0, 0.0), 1.0, 1200, 800, "/tmp/town_mid.png");
        render(&tris, rg[20] + Vec3::new(0.0, 25.0, 0.0), rg[22] + Vec3::new(0.0, 0.0, 0.0), 1.0, 1200, 800, "/tmp/town_mid2.png");
        {
            // a row of houses up close
            let plan = plan_town(l);
            let mut cc = Content::default();
            let mut lan = Vec::new();
            let mut life = Vec::new();
            let mut sink = HouseSink { m: &mut cc.opaque, lanterns: &mut lan, life: &mut life };
            for lt in plan.lots.iter().filter(|lt| lt.r > 55.0 && lt.r < 70.0).take(12) {
                build_house(&mut sink, l, &plan, lt);
            }
            let t2 = collect(&cc, l);
            let lt = plan.lots.iter().filter(|lt| lt.r > 55.0 && lt.r < 70.0).nth(5).unwrap();
            let c3 = Vec3::new(lt.c.x, l.h(lt.c.x, lt.c.y), lt.c.y);
            let f3 = Vec3::new(lt.fwd.x, 0.0, lt.fwd.y);
            render(&t2, c3 + f3 * 25.0 + Vec3::new(8.0, 18.0, 0.0), c3 + Vec3::Y * 6.0, 1.0, 1200, 800, "/tmp/house_close.png");
        }
        {
            let g = l.town.radials[3].clone();
            let gi = g.len() - 9;
            render(&tris, g[gi] + Vec3::new(0.0, 2.0, 0.0), g[gi + 3] + Vec3::new(0.0, 5.0, 0.0), 1.1, 1200, 800, "/tmp/town_gate_in.png");
            render(&tris, g[gi + 7] + Vec3::new(0.0, 4.0, 0.0), g[gi + 3] + Vec3::new(0.0, 5.0, 0.0), 1.1, 1200, 800, "/tmp/town_gate_out.png");
        }
        // the south wall from outside below the cliff
        render(&tris, p + Vec3::new(10.0, -20.0, 165.0), p + Vec3::new(0.0, -5.0, 90.0), 1.0, 1400, 800, "/tmp/town_wall.png");
    }
}
