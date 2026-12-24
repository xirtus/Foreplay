// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! A road on real land: a grid of heights that was shaped together with its routes (TerrainForge's
//! `carve_with_routes`), on which Causeway lays everything smaller than a hand.
//!
//! The land keeps its own shape. For every grid point this knows how far across and along the
//! road it lies, how much grows there, how loose it is, and where water stands. The shader reads
//! the same grid (shaders/road_land.wgsl).
use crate::road::rough;
use foreplay_lattice::util::{clamp, lerp, smooth};
use std::cmp::Ordering;
use std::collections::BinaryHeap;

/// One place along a road's middle, about a metre from the next.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Way {
    pub x: f32,
    pub z: f32,
    pub half: f32,
}

/// Who wore a small path into the land.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum Tread {
    /// Two ruts with a grown strip between them.
    #[default]
    Track = 0,
    /// Smooth packed earth with prints of knobbly tyres.
    Bike = 1,
    /// A narrow line of hoof prints and flattened grass.
    Animal = 2,
    /// Scuffed footholds up a wall.
    Climb = 3,
}

/// Metres between two [`Wheels`] of a ride, and how many riders the ground remembers.
pub const EVERY: f32 = 0.25;
pub const RIDERS: usize = 4;
/// Metres of trail in one length of the tape; every trail begins a new one.
pub const LENGTH: f32 = 64.0;

/// Where the two tyres of a bike ran at one place of a trail, and what they did to it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Wheels {
    /// Across from the trail's middle (m).
    pub front: f32,
    pub rear: f32,
    /// 0 in the air, 1 rolling, more where they land.
    pub press: f32,
    /// How hard they braked and whether the back wheel slid, 0..1.
    pub brake: f32,
    pub skid: f32,
}

/// A path narrower and fainter than the road.
#[derive(Clone, Debug)]
pub struct Trail {
    pub tread: Tread,
    pub way: Vec<Way>,
    /// The last riders over a bike trail, the freshest first: a [`Wheels`] every [`EVERY`] metres.
    pub rides: Vec<Vec<Wheels>>,
}

impl Trail {
    /// Length (m).
    #[must_use]
    pub fn length(&self) -> f32 {
        self.way.windows(2).map(|w| (w[1].x - w[0].x).hypot(w[1].z - w[0].z)).sum()
    }
    /// The place `s` m from its start, as x and z.
    #[must_use]
    pub fn spot(&self, mut s: f32) -> [f32; 2] {
        for w in self.way.windows(2) {
            let l = (w[1].x - w[0].x).hypot(w[1].z - w[0].z);
            if s <= l {
                let t = s / l.max(1e-6);
                return [lerp(w[0].x, w[1].x, t), lerp(w[0].z, w[1].z, t)];
            }
            s -= l;
        }
        self.way.last().map_or([0.0; 2], |w| [w.x, w.z])
    }
}

/// What the land is at one grid point.
#[derive(Clone, Copy, Debug, Default)]
pub struct Plot {
    /// Height above [`Land::base`] (m).
    pub h: f32,
    /// Across from the road's middle (m), positive toward `(-tangent.z, tangent.x)`.
    pub u: f32,
    /// Along the road (m).
    pub s: f32,
    /// Level of standing water above [`Land::base`] (m), far below where there is none.
    pub water: f32,
    /// 0 soft .. 1 hard rock.
    pub hard: f32,
    /// Shade of the bed, 0..1.
    pub tone: f32,
    /// How much of it is overgrown, 0..1.
    pub green: f32,
    /// Loose stony ground: fill, scree, washed ditches, 0..1.
    pub loose: f32,
    /// How much bare rock a cut laid open here, 0..1: steep, not grown over and off the road.
    pub bare: f32,
    /// How worn a small path is here, 0 untouched .. 1 bare and packed.
    pub trod: f32,
    /// How hard its wheels or feet pressed here, 0..1.
    pub packed: f32,
    /// Across from the middle of the nearest small path (m), and along it.
    pub across: f32,
    pub on: f32,
    /// Its half width (m), 0 where none is near.
    pub half: f32,
    pub tread: Tread,
    /// Which [`LENGTH`] of [`Land::tape`] it is on, counted from 1; 0 where no ride is known.
    pub ride: u16,
    /// From the middle of the nearer wheel rut of the road, outward (m); [`NO_WHEEL`] where no
    /// rut was carved.
    pub wheel: f32,
}

/// The masks that come with a grid of heights. Each is as long as the heights, 0..1.
#[derive(Clone, Copy, Debug)]
pub struct Masks<'a> {
    pub hard: &'a [f32],
    pub tone: &'a [f32],
    /// Road surface and trails, bare of plants.
    pub bare: &'a [f32],
    /// Ditches and gullies.
    pub washed: &'a [f32],
    /// Loose ground on top (m).
    pub fill_m: &'a [f32],
    /// Wear of the small paths; below 0.06 is only what grows beside them.
    pub trodden: &'a [f32],
    /// Where their wheels and feet pressed the ground.
    pub packed: &'a [f32],
}

/// A square of land with one road to lay.
#[derive(Clone, Debug)]
pub struct Land {
    pub n: usize,
    pub from: [f32; 2],
    pub cell: f32,
    /// Height that counts as 0 (m).
    pub base: f32,
    pub plots: Vec<Plot>,
    pub way: Vec<Way>,
    /// Distance along the road at each [`Way`].
    along: Vec<f32>,
    pub trails: Vec<Trail>,
    /// The rides of all trails, one after the other: [`RIDERS`] for every place.
    pub tape: Vec<[Wheels; RIDERS]>,
}

/// How far from its middle a small path's own frame is kept (m).
pub const BESIDE: f32 = 2.4;
/// How far from its middle a road's own frame is kept (m).
const NEAR: f32 = 9.0;
pub const DRY: f32 = -99.0;
pub const NO_WHEEL: f32 = 9.0;

impl Land {
    /// `height` in metres, `n` by `n`, rows along x and then z. Traffic keeps the road bare up to
    /// `worn` m from its middle; plants close in beyond that.
    #[must_use]
    pub fn new(n: usize, from: [f32; 2], cell: f32, height: &[f32], masks: &Masks<'_>, way: Vec<Way>, worn: f32) -> Land {
        assert!(height.len() == n * n && way.len() > 1, "a square of heights and a road");
        let base = height.iter().sum::<f32>() / height.len() as f32;
        let mut along = vec![0.0f32];
        for w in way.windows(2) {
            along.push(along[along.len() - 1] + (w[1].x - w[0].x).hypot(w[1].z - w[0].z));
        }
        let at = |i: usize, j: usize| height[j.min(n - 1) * n + i.min(n - 1)];
        let plots = (0..n * n)
            .map(|k| Plot { h: height[k] - base, u: 1e3, s: 0.0, water: DRY, hard: masks.hard[k], tone: masks.tone[k], wheel: NO_WHEEL, ..Plot::default() })
            .collect();
        let mut land = Land { n, from, cell, base, plots, way, along, trails: Vec::new(), tape: Vec::new() };
        land.ease_walls(masks.bare);
        land.find_way();
        for (k, p) in land.plots.iter_mut().enumerate() {
            let (i, j) = (k % n, k / n);
            let (x, z) = (from[0] + i as f32 * cell, from[1] + j as f32 * cell);
            // the steepness of the ground a stride wide
            let r = (0.25 / cell).ceil() as usize;
            let run = 2.0 * r as f32 * cell;
            let steep = ((at(i + r, j) - at(i.saturating_sub(r), j)) / run).hypot((at(i, j + r) - at(i, j.saturating_sub(r))) / run);
            // earth heaped up beside a road grows over in patches, so its outline never shows
            let heaped = smooth(0.0, 0.5, masks.fill_m[k]) * smooth(0.05, 0.75, rough(x, z, 2.6, 4, 8) + 0.22 * masks.fill_m[k]);
            p.loose = heaped.max(masks.washed[k]);
            let trod = masks.bare[k] * if p.u.abs() < NEAR { smooth(worn + 0.45, worn, p.u.abs()) } else { 1.0 };
            let patch = 0.5 * rough(x, z, 1.3, 4, 5) + 0.35 * rough(x, z, 0.28, 2, 6);
            // roots hold on up to about 40 degrees; loose and washed ground stays barer
            p.green = smooth(1.05, 0.62, steep + 0.45 * patch) * smooth(0.95, 0.25, p.loose + 0.7 * patch) * smooth(0.75, 0.10, trod + 0.35 * patch);
            // feet and wheels wear the grass off in patches, the middle first; a faint path
            // keeps most of it
            p.trod = smooth(0.06, 0.50, masks.trodden[k]);
            p.packed = masks.packed[k];
            let worn_off = p.trod.max(1.4 * p.packed);
            p.green *= smooth(0.85, 0.12, worn_off + 0.22 * patch);
            let rock = steep + 0.45 * rough(x, z, 0.6, 2, 7) + 0.35 * (p.hard - 0.5);
            // a tread is never this steep, so there a path only touches the rock
            p.bare = smooth(0.55, 0.85, rock) * smooth(0.70, 0.35, p.green) * smooth(worn + 0.1, worn + 0.6, p.u.abs()) * smooth(0.25, 0.08, p.packed).max(smooth(0.9, 1.3, steep));
        }
        land
    }

    /// A wall steeper than the grid can draw comes as a stair of single cells: round it off. The
    /// road itself keeps every centimetre.
    fn ease_walls(&mut self, bare: &[f32]) {
        let n = self.n;
        for _ in 0..10 {
            let h: Vec<f32> = self.plots.iter().map(|p| p.h).collect();
            for j in 1..n - 1 {
                for i in 1..n - 1 {
                    let k = j * n + i;
                    let steep = (h[k + 1] - h[k - 1]).hypot(h[k + n] - h[k - n]) / (2.0 * self.cell);
                    let ease = smooth(0.8, 1.4, steep) * (1.0 - bare[k]);
                    if ease > 0.0 {
                        let side = h[k - 1] + h[k + 1] + h[k - n] + h[k + n];
                        let corner = h[k - n - 1] + h[k - n + 1] + h[k + n - 1] + h[k + n + 1];
                        self.plots[k].h = lerp(h[k], 0.25 * h[k] + 0.125 * side + 0.0625 * corner, ease);
                    }
                }
            }
        }
    }

    /// Lay small paths: each grid point beside one learns its place across and along it. Where two
    /// meet, the one whose middle is nearer in its own widths counts.
    pub fn lay_trails(&mut self, trails: Vec<Trail>) {
        let (n, cell) = (self.n, self.cell);
        for trail in &trails {
            let long = (LENGTH / EVERY) as usize;
            // the ground can tell 4095 lengths apart; trails beyond that go without tracks
            let first = (!trail.rides.is_empty()).then_some(self.tape.len() / long + 1);
            let places = trail.rides.iter().map(Vec::len).max().unwrap_or(0);
            self.tape.extend((0..places).map(|i| std::array::from_fn(|r| trail.rides.get(r).and_then(|r| r.get(i)).copied().unwrap_or_default())));
            self.tape.resize(self.tape.len().next_multiple_of(long), Default::default());
            let mut along = 0.0;
            for w in trail.way.windows(2) {
                let (a, b) = (w[0], w[1]);
                let (ex, ez) = (b.x - a.x, b.z - a.z);
                let l = ex.hypot(ez).max(1e-5);
                let cells = |lo: f32, hi: f32, from: f32| {
                    let i = |v: f32| clamp((v - from) / cell, 0.0, (n - 1) as f32) as usize;
                    i(lo - BESIDE)..=i(hi + BESIDE)
                };
                for j in cells(a.z.min(b.z), a.z.max(b.z), self.from[1]) {
                    for i in cells(a.x.min(b.x), a.x.max(b.x), self.from[0]) {
                        let (dx, dz) = (self.from[0] + i as f32 * cell - a.x, self.from[1] + j as f32 * cell - a.z);
                        let t = clamp((dx * ex + dz * ez) / (l * l), 0.0, 1.0);
                        let far = (dx - t * ex).hypot(dz - t * ez);
                        let half = lerp(a.half, b.half, t);
                        let p = &mut self.plots[j * n + i];
                        if far < BESIDE && (p.half == 0.0 || far / half < p.across.abs() / p.half) {
                            p.across = if ex * dz - ez * dx < 0.0 { -far } else { far };
                            p.on = along + t * l;
                            p.half = half;
                            p.tread = trail.tread;
                            p.ride = first.and_then(|f| u16::try_from(f + (p.on / LENGTH) as usize).ok()).filter(|r| *r < 4096).unwrap_or(0);
                        }
                    }
                }
                along += l;
            }
        }
        for p in self.plots.iter_mut().filter(|p| p.half > 0.0 && p.tread == Tread::Bike) {
            // tyres throw the stones out to both edges
            let edge = p.across.abs() / p.half;
            p.loose = p.loose.max(0.45 * p.trod.max(0.3) * smooth(0.6, 1.0, edge) * smooth(1.7, 1.1, edge));
        }
        self.trails = trails;
    }

    /// Which way the small path beside a place runs, as an angle from x toward z.
    #[must_use]
    pub fn heading(&self, x: f32, z: f32) -> f32 {
        let d = |a: &Plot, b: &Plot| if (a.across - b.across).abs() < 1.0 { a.across - b.across } else { 0.0 };
        let e = self.cell;
        let (gx, gz) = (d(self.plot(x + e, z), self.plot(x - e, z)), d(self.plot(x, z + e), self.plot(x, z - e)));
        (-gx).atan2(gz)
    }

    /// Give each grid point near the road its place across and along it.
    fn find_way(&mut self) {
        let (n, cell) = (self.n, self.cell);
        for k in 0..self.way.len() - 1 {
            let (a, b) = (self.way[k], self.way[k + 1]);
            let (ex, ez) = (b.x - a.x, b.z - a.z);
            let l2 = (ex * ex + ez * ez).max(1e-9);
            let l = l2.sqrt();
            let cells = |lo: f32, hi: f32, from: f32| {
                let i = |v: f32| clamp((v - from) / cell, 0.0, (n - 1) as f32) as usize;
                i(lo - NEAR)..=i(hi + NEAR)
            };
            for j in cells(a.z.min(b.z), a.z.max(b.z), self.from[1]) {
                for i in cells(a.x.min(b.x), a.x.max(b.x), self.from[0]) {
                    let (dx, dz) = (self.from[0] + i as f32 * cell - a.x, self.from[1] + j as f32 * cell - a.z);
                    let t = clamp((dx * ex + dz * ez) / l2, 0.0, 1.0);
                    let far = (dx - t * ex).hypot(dz - t * ez);
                    let p = &mut self.plots[j * n + i];
                    if far < p.u.abs() {
                        p.u = if (ex * dz - ez * dx) < 0.0 { -far } else { far };
                        p.s = self.along[k] + t * l;
                    }
                }
            }
        }
    }

    /// Length of the road (m).
    #[must_use]
    pub fn length(&self) -> f32 {
        self.along[self.along.len() - 1]
    }

    /// From the road's frame to the land: `u` across, `s` along.
    #[must_use]
    pub fn spot(&self, u: f32, s: f32) -> [f32; 2] {
        let k = self.along.partition_point(|&a| a <= s).clamp(1, self.along.len() - 1) - 1;
        let (a, b) = (self.way[k], self.way[k + 1]);
        let l = (self.along[k + 1] - self.along[k]).max(1e-6);
        let t = (s - self.along[k]) / l;
        let (ex, ez) = ((b.x - a.x) / l, (b.z - a.z) / l);
        [lerp(a.x, b.x, t) - ez * u, lerp(a.z, b.z, t) + ex * u]
    }

    /// The nine grid points about a place and how much each counts: a surface without creases.
    fn nine(&self, x: f32, z: f32) -> [(usize, f32); 9] {
        let top = self.n as f32 - 2.0;
        let (fx, fz) = (clamp((x - self.from[0]) / self.cell, 1.0, top), clamp((z - self.from[1]) / self.cell, 1.0, top));
        let (i, j) = ((fx + 0.5).floor().min(top), (fz + 0.5).floor().min(top));
        let w = |t: f32| [0.5 * (0.5 - t).powi(2), 0.75 - t * t, 0.5 * (0.5 + t).powi(2)];
        let (a, b) = (w(fx - i), w(fz - j));
        std::array::from_fn(|k| ((j as usize + k / 3 - 1) * self.n + i as usize + k % 3 - 1, a[k % 3] * b[k / 3]))
    }

    /// Height of the land above [`Land::base`], as the shader sees it.
    #[must_use]
    pub fn height(&self, x: f32, z: f32) -> f32 {
        self.nine(x, z).iter().map(|&(k, w)| self.plots[k].h * w).sum()
    }

    /// How much bare rock there is at a place, 0..1.
    #[must_use]
    pub fn bare(&self, x: f32, z: f32) -> f32 {
        self.nine(x, z).iter().map(|&(k, w)| self.plots[k].bare * w).sum()
    }

    /// The nearest grid point.
    #[must_use]
    pub fn plot(&self, x: f32, z: f32) -> &Plot {
        let i = |v: f32, o: f32| clamp((v - o) / self.cell + 0.5, 0.0, (self.n - 1) as f32) as usize;
        &self.plots[i(z, self.from[1]) * self.n + i(x, self.from[0])]
    }

    /// Fall of the land along x and z.
    #[must_use]
    pub fn slope(&self, x: f32, z: f32) -> [f32; 2] {
        let e = 0.15;
        [(self.height(x + e, z) - self.height(x - e, z)) / (2.0 * e), (self.height(x, z + e) - self.height(x, z - e)) / (2.0 * e)]
    }

    /// From the road's frame to the world, `y` above the land.
    #[must_use]
    pub fn place(&self, p: [f32; 3]) -> [f32; 3] {
        let [x, z] = self.spot(p[0], p[2]);
        [x, self.height(x, z) + p[1], z]
    }

    /// A shower: water runs to the lowest way out and stands in what has none, up to `deep` m.
    pub fn rain(&mut self, deep: f32) {
        #[derive(PartialEq)]
        struct Way(f32, usize);
        impl Eq for Way {}
        impl PartialOrd for Way {
            fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
                Some(self.cmp(o))
            }
        }
        impl Ord for Way {
            fn cmp(&self, o: &Self) -> Ordering {
                o.0.total_cmp(&self.0).then(o.1.cmp(&self.1))
            }
        }
        let n = self.n;
        let mut level = vec![f32::INFINITY; n * n];
        let mut open = BinaryHeap::new();
        for k in 0..n * n {
            let (i, j) = (k % n, k / n);
            if i == 0 || j == 0 || i + 1 == n || j + 1 == n {
                level[k] = self.plots[k].h;
                open.push(Way(level[k], k));
            }
        }
        while let Some(Way(l, k)) = open.pop() {
            let (i, j) = (k % n, k / n);
            let next = [(i > 0).then(|| k - 1), (i + 1 < n).then_some(k + 1), (j > 0).then(|| k - n), (j + 1 < n).then_some(k + n)];
            for q in next.into_iter().flatten() {
                if level[q].is_infinite() {
                    level[q] = self.plots[q].h.max(l);
                    open.push(Way(level[q], q));
                }
            }
        }
        // a pool deeper than the shower fills stands lower, but still level
        let mut water = vec![DRY; n * n];
        let mut pool = Vec::new();
        for k in 0..n * n {
            if water[k] > DRY || level[k] - self.plots[k].h <= 0.002 {
                continue;
            }
            pool.clear();
            pool.push(k);
            water[k] = level[k];
            let (mut done, mut most) = (0, 0.0f32);
            while done < pool.len() {
                let q = pool[done];
                done += 1;
                most = most.max(level[q] - self.plots[q].h);
                let (i, j) = (q % n, q / n);
                let next = [(i > 0).then(|| q - 1), (i + 1 < n).then_some(q + 1), (j > 0).then(|| q - n), (j + 1 < n).then_some(q + n)];
                for o in next.into_iter().flatten() {
                    if water[o] == DRY && level[o] - self.plots[o].h > 0.002 {
                        water[o] = level[o];
                        pool.push(o);
                    }
                }
            }
            // a film no deeper than the stones just drains
            let kept = pool.len() > 11 && most > 0.008;
            for &q in &pool {
                water[q] = if kept { water[q] - (most - deep).max(0.0) } else { 0.5 * DRY };
            }
        }
        water.iter_mut().filter(|w| **w < 0.4 * DRY).for_each(|w| *w = DRY);
        // the level is known a few points past the shore, so that the shore lies between points
        for _ in 0..3 {
            let was = water.clone();
            for k in 0..n * n {
                if was[k] == DRY {
                    let (i, j) = (k % n, k / n);
                    for b in j.saturating_sub(1)..=(j + 1).min(n - 1) {
                        for a in i.saturating_sub(1)..=(i + 1).min(n - 1) {
                            // over the lip the ground falls away, and no water goes there
                            let l = was[b * n + a];
                            if l < self.plots[k].h + 0.002 {
                                water[k] = water[k].max(l);
                            }
                        }
                    }
                }
            }
        }
        for (p, w) in self.plots.iter_mut().zip(water) {
            p.water = w;
        }
    }
}

#[cfg(feature = "terrain")]
impl Land {
    /// Take over the land and route number `route` that TerrainForge formed together.
    #[must_use]
    pub fn formed(o: &foreplay_terrain::landform::RouteCarveOutput, route: usize, worn: f32) -> Land {
        let g = &o.land.height;
        let n = g.width as usize;
        let all = |m: &foreplay_terrain::MaskField| -> Vec<f32> { (0..n * n).map(|k| m.get_f32((k % n) as u32, (k / n) as u32)).collect() };
        let from = g.cell_world_pos(0, 0);
        let way = o.routes[route].stations.iter().map(|s| Way { x: s.center.x, z: s.center.z, half: s.half_width_m }).collect();
        let mut land = Land::new(
            n,
            [from.x, from.y],
            g.cell_size,
            &g.data,
            &Masks { hard: &all(&o.land.hardness), tone: &all(&o.land.bed_tone), bare: &all(&o.footprint), washed: &all(&o.washed), fill_m: &all(&o.fill_m), trodden: &all(&o.trodden), packed: &all(&o.compaction) },
            way,
            worn,
        );
        for p in land.plots.iter_mut().filter(|p| p.u.abs() < NEAR) {
            p.wheel = o.routes[route].from_wheel(p.s, p.u).unwrap_or(NO_WHEEL);
        }
        land.lay_trails(o.paths.iter().map(trail).collect());
        land
    }
}

#[cfg(feature = "terrain")]
fn trail(p: &foreplay_terrain::landform::LandPath) -> Trail {
    use foreplay_terrain::landform::PathKind;
    let tread = match p.kind {
        PathKind::Track => Tread::Track,
        PathKind::Bike => Tread::Bike,
        PathKind::Animal => Tread::Animal,
        PathKind::Climb => Tread::Climb,
    };
    let rides = if tread == Tread::Bike {
        use foreplay_terrain::landform::tyres::{Rider, ride};
        let seed = p.stations.first().map_or(0, |s| (s.center.x * 13.0 + s.center.z * 7.0) as i32 as u32);
        (0..RIDERS as u32).map(|k| ride(p, Rider::number(k, seed)).iter().map(|t| Wheels { front: t.front, rear: t.rear, press: t.press, brake: t.brake, skid: t.skid }).collect()).collect()
    } else {
        Vec::new()
    };
    Trail { tread, rides, way: p.stations.iter().map(|s| Way { x: s.center.x, z: s.center.z, half: p.half_width_m }).collect() }
}
