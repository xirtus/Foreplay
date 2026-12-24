// SPDX-License-Identifier: MPL-2.0
//! The city on the street plan of `foreplay_isla::streets`: roadways, pavements, squares, and
//! what stands on the blocks.

use std::cell::RefCell;
use std::collections::HashMap;

use bevy_math::{DVec2, DVec3, IVec2, Vec3, Vec3Swizzles};
use foreplay_isla::town::{Draft, Site, Street, Use};
use foreplay_isla::streets::{Block, Manner, Plot, Use as Ground, streets};
use foreplay_isla::{DISTRICTS, District, Isla, LANDMARKS, Landmark, Quarter, smooth};
use foreplay_homestead::dress::{DressOptions, dress};
use foreplay_homestead::plan::{self, HouseBrief, HouseForm};
use foreplay_polyamour::building_model::{BuildingModel, Stuff};
use foreplay_polyamour::city_paris::{HaussmannSpec, haussmann};
use foreplay_polyamour::landmark_set::landmark;
use foreplay_polyamour::morocco_riad::{ADDED, FRONT, RiadSpec, SHUTTER, fes_riad};
use foreplay_polyamour::sf_victorian::{RowHouseSpec, RowStyle, row_house};
use foreplay_polyamour::skyline_kit::Mesher;

use crate::city::{self, mat};
use crate::house::{self, House, Scene, Shared};
use crate::kit::{Job, Kind, Kit, Loose, Skin, foot, make};
use crate::land::{LAND, unit};
use crate::lots;
use crate::render::Res;

/// Side of the squares the city's ground is laid in.
const CELL: f64 = 6.0;

/// Most triangles of a house that stands in many copies.
const LIGHT: usize = 85_000;

/// What a district's streets and lots are like; where they lie is in `foreplay_isla::streets`.
#[derive(Clone, Copy)]
struct Look {
    /// Material of the roadway.
    paving: u32,
    /// Plants and dirt of the ground between the houses, as the land's material takes them.
    ground: [f64; 2],
    /// Free space between two houses, at least and at most.
    gap: [f64; 2],
    /// Property line to house front.
    setback: f64,
    /// Farthest a house stands out of line, radians.
    crooked: f64,
    /// Metres between street trees; 0 for none.
    trees: f64,
}

/// The houses of a kind of district, ready to be put up.
struct Set {
    look: Look,
    inner: Vec<Kit>,
    corners: Vec<Kit>,
    /// For a district with shops in its main street only: the houses in the other streets.
    outer: Vec<Kit>,
    foot: u32,
}

fn high(isla: &Isla, p: DVec2) -> f64 {
    f64::from(isla.height(p.x as f32, p.y as f32))
}

fn left(d: DVec2) -> DVec2 {
    DVec2::new(-d.y, d.x)
}

/// A line walked by its length.
struct Walk<'a> {
    line: &'a [DVec2],
    long: f64,
}

impl<'a> Walk<'a> {
    fn new(line: &'a [DVec2]) -> Self {
        Self { line, long: line.windows(2).map(|w| w[0].distance(w[1])).sum() }
    }
    fn at(&self, mut t: f64) -> DVec2 {
        for w in self.line.windows(2) {
            let l = w[0].distance(w[1]);
            if t <= l {
                return w[0].lerp(w[1], t / l.max(1e-9));
            }
            t -= l;
        }
        self.line[self.line.len() - 1]
    }
}

/// Points at most `step` metres apart, corners included.
fn fine(line: &[DVec2], step: f64) -> Vec<DVec2> {
    let mut out = vec![line[0]];
    for w in line.windows(2) {
        let n = (w[0].distance(w[1]) / step).ceil().max(1.0) as u32;
        out.extend((1..=n).map(|i| w[0].lerp(w[1], f64::from(i) / f64::from(n))));
    }
    out
}

/// Which way to go from every point to stay beside the line, a little longer at corners.
fn beside(line: &[DVec2], closed: bool) -> Vec<DVec2> {
    let n = line.len();
    (0..n)
        .map(|i| {
            let before = if i > 0 { Some(line[i] - line[i - 1]) } else if closed { Some(line[0] - line[n - 2]) } else { None };
            let after = if i + 1 < n { Some(line[i + 1] - line[i]) } else if closed { Some(line[1] - line[0]) } else { None };
            let (a, b) = (left(before.or(after).unwrap_or(DVec2::X).normalize_or(DVec2::X)), left(after.or(before).unwrap_or(DVec2::X).normalize_or(DVec2::X)));
            let m = (a + b).normalize_or(a);
            m / m.dot(a).max(0.55)
        })
        .collect()
}

/// The point of a line that lies nearest to `p`.
fn nearest(line: &[DVec2], p: DVec2) -> DVec2 {
    let on = |l: &[DVec2]| l[0].lerp(l[1], ((p - l[0]).dot(l[1] - l[0]) / (l[1] - l[0]).length_squared().max(1e-9)).clamp(0.0, 1.0));
    line.windows(2).map(on).min_by(|a, b| a.distance_squared(p).total_cmp(&b.distance_squared(p))).unwrap_or(DVec2::INFINITY)
}

/// Rows for the other side of a line (`side` -1), so that they still look up.
fn faced(rows: [(f64, f64); 4], side: f64) -> [(f64, f64); 4] {
    let mut rows = rows.map(|(a, up)| (a * side, up));
    rows.sort_by(|p, q| p.0.total_cmp(&q.0));
    rows
}

fn holds(poly: &[DVec2], p: DVec2) -> bool {
    let n = poly.len();
    (0..n).filter(|&i| { let (a, b) = (poly[i], poly[(i + 1) % n]); (a.y > p.y) != (b.y > p.y) && p.x < a.x + (b.x - a.x) * (p.y - a.y) / (b.y - a.y) }).count() % 2 == 1
}

/// A house's ground: middle, unit vector along the front, half sizes.
type Rect = (DVec2, DVec2, DVec2);

fn corners(r: &Rect, less: f64) -> [DVec2; 4] {
    let h = r.2 - less;
    [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)].map(|(x, y)| r.0 + r.1 * (h.x * x) + left(r.1) * (h.y * y))
}

fn overlap(a: &Rect, b: &Rect) -> bool {
    if a.0.distance(b.0) > a.2.length() + b.2.length() {
        return false;
    }
    let (p, q) = (corners(a, 0.2), corners(b, 0.2));
    [a.1, left(a.1), b.1, left(b.1)].iter().all(|axis| {
        let span = |c: &[DVec2; 4]| c.iter().map(|v| v.dot(*axis)).fold((f64::MAX, f64::MIN), |(lo, hi), x| (lo.min(x), hi.max(x)));
        let ((a0, a1), (b0, b1)) = (span(&p), span(&q));
        a0 < b1 && b0 < a1
    })
}

struct Place<'a> {
    isla: &'a Isla,
    /// Level ground filled up under the large buildings: plot, height and width of the bank.
    terraces: Vec<(Plot, f64, f64)>,
    /// Where every street and building is noted.
    book: &'a RefCell<Draft>,
}

impl Place<'_> {
    /// Free of the island's own roads.
    fn free(&self, p: DVec2) -> bool {
        let g = self.isla.map.height_field().world_to_grid(p.as_vec2()).round().as_uvec2();
        self.isla.map.land.footprint.get_f32(g.x, g.y) < 0.03
    }
    fn floor(&self, p: DVec2) -> f64 {
        self.terraces.iter().fold(high(self.isla, p), |h, (plot, level, bank)| {
            let out = plot.out(p).max(0.0) / bank;
            if out >= 1.0 { h } else { h.max(h + (level - h) * (1.0 - out * out * (3.0 - 2.0 * out))) }
        })
    }
    /// Upwards from the floor.
    fn up(&self, p: DVec2) -> DVec3 {
        let e = 1.5;
        let h = self.floor(p);
        DVec3::new(h - self.floor(p + DVec2::X * e), e, h - self.floor(p + DVec2::Y * e)).normalize()
    }

    /// What grows on the land outside the blocks, and how bare it is trodden.
    fn wild(&self, p: DVec2) -> [f64; 2] {
        let m = &self.isla.map;
        let g = m.height_field().world_to_grid(p.as_vec2()).round().as_uvec2();
        let worn = (m.land.trodden.get_f32(g.x, g.y) * 0.75).max(m.land.compaction.get_f32(g.x, g.y) * 0.8);
        [f64::from(m.ground.grass.get_f32(g.x, g.y).max(m.ground.trees.get_f32(g.x, g.y))), f64::from(worn)]
    }

    /// The ground under everything, a little below the streets.
    fn sheet(&self, s: &mut Scene, looks: &dyn Fn(usize) -> [f64; 2], dirt: &dyn Fn(usize) -> bool) {
        let plan = streets();
        let cell = |p: DVec2| (p / CELL).floor().as_ivec2();
        let mut own: HashMap<IVec2, [f64; 2]> = HashMap::new();
        for b in plan.blocks.iter().filter(|b| b.what != Ground::Own) {
            let mark = if b.what == Ground::Park { [0.95, 0.0] } else { looks(b.district) };
            let (lo, hi) = (b.kerb.iter().fold(DVec2::MAX, |a, &p| a.min(p)), b.kerb.iter().fold(DVec2::MIN, |a, &p| a.max(p)));
            let (lo, hi) = (cell(lo), cell(hi));
            for c in (lo.y..=hi.y).flat_map(|y| (lo.x..=hi.x).map(move |x| IVec2::new(x, y))) {
                if holds(&b.kerb, (c.as_dvec2() + 0.5) * CELL) {
                    own.insert(c, mark);
                }
            }
        }
        // the land under a trodden lane is trodden as well, where it comes up through it
        for w in plan.ways.iter().filter(|w| w.name.is_none() && dirt(w.district)) {
            for p in fine(&w.line, CELL * 0.4) {
                let (lo, hi) = (cell(p - w.half - CELL), cell(p + w.half + CELL));
                for c in (lo.y..=hi.y).flat_map(|y| (lo.x..=hi.x).map(move |x| IVec2::new(x, y))) {
                    own.entry(c).or_insert_with(|| looks(w.district));
                }
            }
        }
        let far = (4096.0 / CELL / 32.0) as i32;
        for (tj, ti) in (-far..far).flat_map(|j| (-far..far).map(move |i| (j, i))) {
            let mut land = Mesher::default();
            for (j, i) in (0..32).flat_map(|j| (0..32).map(move |i| (j, i))) {
                let c = IVec2::new(ti * 32 + i, tj * 32 + j);
                if plan.depth(((c.as_dvec2() + 0.5) * CELL).as_vec2()) < 7.0 {
                    continue;
                }
                let mark = own.get(&c).copied();
                let corners = [(0, 0), (0, 1), (1, 1), (1, 0)].map(|(a, b)| {
                    let p = (c + IVec2::new(a, b)).as_dvec2() * CELL;
                    land.v(DVec3::new(p.x, self.floor(p) - 0.03 - 0.3 * (1.0 - f64::from(smooth(7.0, 12.0, plan.depth(p.as_vec2())))), p.y), self.up(p), DVec2::from(mark.unwrap_or_else(|| self.wild(p))), 0.0)
                });
                land.quad(corners);
            }
            s.once(&land.done(), LAND, DVec3::ZERO, 0.0);
        }
    }

    /// One band along a line; `rows` are metres to the side and up, `mark` gives uv and aux.
    fn band(&self, s: &mut Scene, line: &[DVec2], closed: bool, rows: &[(f64, f64)], material: u32, mark: &dyn Fn(f64, f64) -> (DVec2, f64)) {
        let side = beside(line, closed);
        let mut m = Mesher::default();
        let mut last: Vec<u32> = Vec::new();
        let mut t = 0.0;
        for i in 0..line.len() {
            t += if i > 0 { line[i].distance(line[i - 1]) } else { 0.0 };
            let ids: Vec<u32> = rows
                .iter()
                .map(|&(a, up)| {
                    let q = line[i] + side[i] * a;
                    let (uv, aux) = mark(a, t);
                    m.v(DVec3::new(q.x, self.floor(q) + up, q.y), self.up(q), uv, aux)
                })
                .collect();
            for k in 1..ids.len() {
                if !last.is_empty() {
                    m.quad([last[k - 1], last[k], ids[k], ids[k - 1]]);
                }
            }
            last = ids;
        }
        s.once(&m.done(), material, DVec3::ZERO, 0.0);
    }

    /// Roadways with a crown, and the open places where they meet.
    fn roadways(&self, s: &mut Scene, looks: &dyn Fn(usize) -> u32, here: &dyn Fn(usize) -> bool) {
        let earth = |half: f64| move |a: f64, _: f64| (DVec2::new(0.0, 0.95 - 0.35 * (a / half).powi(2)), 0.0);
        for (k, w) in streets().ways.iter().enumerate().filter(|(_, w)| w.name.is_some() || here(w.district)) {
            let paving = if w.name.is_some() { mat::ASPHALT } else { looks(w.district) };
            // crossing streets never lie in one plane
            let up = 0.003 * (k % 5) as f64 + if w.name.is_some() { 0.02 } else { 0.0 };
            let rows = [(-w.half, 0.02 + up), (-w.half * 0.5, 0.09 + up), (0.0, 0.12 + up), (w.half * 0.5, 0.09 + up), (w.half, 0.02 + up)];
            for part in fine(&w.line, 4.0).chunks(60).scan(None, |last: &mut Option<DVec2>, c| {
                // each part starts where the last one ended
                let part: Vec<DVec2> = last.iter().copied().chain(c.iter().copied()).collect();
                *last = c.last().copied();
                Some(part)
            }) {
                if part.len() < 2 {
                    continue;
                }
                if paving == LAND {
                    self.band(s, &part, false, &rows, LAND, &earth(w.half));
                } else {
                    self.band(s, &part, false, &rows, paving, &|a, t| (DVec2::new(a, t), w.half / 20.0));
                }
            }
        }
        let mut tarred = Mesher::default();
        let mut trodden = Mesher::default();
        for &(p, half) in &streets().junctions {
            let Some(d) = DISTRICTS.iter().position(|d| d.contains(p.as_vec2())).filter(|&d| here(d)) else { continue };
            let lane = looks(d) == LAND && half < 4.0;
            let m = if lane { &mut trodden } else { &mut tarred };
            let uv = if lane { DVec2::new(0.0, 0.9) } else { p };
            let mid = m.v(DVec3::new(p.x, self.floor(p) + 0.105, p.y), self.up(p), uv, 0.0);
            let rim: Vec<u32> = (0..12)
                .map(|i| {
                    let a = f64::from(i) / 12.0 * std::f64::consts::TAU;
                    let q = p + DVec2::new(a.cos(), a.sin()) * (half * 1.2 + 1.0);
                    m.v(DVec3::new(q.x, self.floor(q) + 0.02, q.y), self.up(q), uv, 0.0)
                })
                .collect();
            for i in 0..12 {
                m.tri([mid, rim[i], rim[(i + 1) % 12]]);
            }
        }
        s.once(&tarred.done(), mat::ASPHALT, DVec3::ZERO, 0.0);
        s.once(&trodden.done(), LAND, DVec3::ZERO, 0.0);
    }

    /// Kerbs and pavements round the blocks, and small squares paved all over.
    fn pavements(&self, s: &mut Scene, here: &dyn Fn(usize) -> bool) {
        for b in streets().blocks.iter().filter(|b| b.what != Ground::Own && here(b.district) && b.kerb.len() > 2) {
            let mut ring = b.kerb.clone();
            ring.push(ring[0]);
            let ring = fine(&ring, 5.0);
            if b.walk > 0.0 {
                let rows = [(0.0, -0.03), (0.02, 0.15), (b.walk, 0.19), (b.walk + 0.02, -0.4)];
                self.band(s, &ring, true, &rows, mat::SIDEWALK, &|a, t| (DVec2::new(a, t), 0.4));
            }
            if b.walk > 0.0 && b.lot.len() > 2 {
                self.bank(s, &ring, true, b.walk, 1.0, 0.9);
            }
            let middle = b.kerb.iter().sum::<DVec2>() / b.kerb.len() as f64;
            let wide = b.kerb.iter().map(|p| p.distance(middle)).fold(0.0, f64::max);
            if b.what == Ground::Park && b.lot.len() > 2 && wide < 45.0 && b.walk > 0.0 && holds(&b.lot, middle) {
                self.court(s, &b.lot, middle);
            }
        }
    }

    /// Grass that comes up to the back of a pavement and falls to the garden behind it.
    fn bank(&self, s: &mut Scene, line: &[DVec2], closed: bool, walk: f64, side: f64, wide: f64) {
        let rows = [(walk - 0.03, 0.165), (walk + wide * 0.35, 0.10), (walk + wide, -0.12), (walk + wide * 1.7, -0.55)];
        let rows = faced(rows, side);
        self.band(s, line, closed, &rows, LAND, &|_, t| (DVec2::new(0.8, 0.06 + 0.05 * (t * 0.4).sin()), 0.0));
    }

    /// The cut end of a pavement that lies between `a` at the kerb and `b`, seen from both sides.
    fn stop(&self, m: &mut Mesher, a: DVec2, b: DVec2) {
        let out = left((b - a).normalize_or(DVec2::X));
        for n in [out, -out] {
            let ids = [(a, -0.5), (b, -0.5), (b, 0.19), (a, 0.15)].map(|(p, up)| m.v(DVec3::new(p.x, self.floor(p) + up, p.y), DVec3::new(n.x, 0.0, n.y), DVec2::new(0.1, 0.1), 0.4));
            m.quad(if n == out { ids } else { [ids[3], ids[2], ids[1], ids[0]] });
        }
    }

    /// Pavements along the outermost streets, on the side where no block brings one of its own.
    fn rims(&self, s: &mut Scene, here: &dyn Fn(usize) -> bool) {
        let plan = streets();
        let bounds: Vec<(DVec2, DVec2)> = plan.blocks.iter().map(|b| (b.kerb.iter().fold(DVec2::MAX, |a, &p| a.min(p)), b.kerb.iter().fold(DVec2::MIN, |a, &p| a.max(p)))).collect();
        // the island's own roads run into the city here and there
        let island: Vec<(Vec<DVec2>, f64)> = self.book.borrow().streets.iter().map(|r| (r.line.iter().map(|p| p.as_dvec2()).collect(), f64::from(r.width) * 0.5)).filter(|r| r.1 > 2.0).collect();
        let taken = |p: DVec2, own: &dyn Fn(usize) -> bool| {
            plan.blocks.iter().zip(&bounds).any(|(b, (lo, hi))| p.cmpge(*lo).all() && p.cmple(*hi).all() && holds(&b.kerb, p))
                || plan.plots.iter().any(|q| q.out(p) < 0.5)
                || plan.ways.iter().enumerate().any(|(k, w)| !own(k) && nearest(&w.line, p).distance(p) < w.half + 0.3)
                || island.iter().any(|(line, half)| nearest(line, p).distance(p) < half + 0.3)
        };
        let mut long = 0.0;
        let mut ends = Mesher::default();
        for (k, w) in plan.ways.iter().enumerate().filter(|(_, w)| w.name.is_some() || here(w.district)) {
            let walk = Manner::of(&DISTRICTS[w.district]).walk;
            if walk <= 0.0 {
                continue;
            }
            let line = fine(&w.line, 1.0);
            let out = beside(&line, false);
            for side in [-1.0, 1.0] {
                let open: Vec<bool> = line.iter().zip(&out).map(|(&p, &o)| ![0.3, walk * 0.5, walk + 0.4].iter().any(|a| taken(p + o * side * (w.half + a), &|j| j == k))).collect();
                let mut i = 0;
                while i < line.len() {
                    let n = open[i..].iter().take_while(|o| **o).count();
                    if n >= 6 {
                        let run = &line[i..i + n];
                        let rows = [(0.0, -0.03), (0.02, 0.15), (walk, 0.19), (walk + 0.02, -0.4)];
                        let rows = faced(rows.map(|(a, up)| (w.half + a, up)), side);
                        self.band(s, run, false, &rows, mat::SIDEWALK, &|a, t| (DVec2::new(a.abs() - w.half, t), 0.4));
                        self.bank(s, run, false, w.half + walk, side, 1.8);
                        for at in [i, i + n - 1] {
                            let [a, b] = [w.half, w.half + walk].map(|a| line[at] + out[at] * side * a);
                            self.stop(&mut ends, a, b);
                        }
                        long += Walk::new(run).long;
                    }
                    i += n.max(1);
                }
            }
        }
        // round the outside of a bend, where two straight ones leave a gap; a finger lower than they
        for &(p, _) in &plan.junctions {
            let meet: Vec<usize> = (0..plan.ways.len()).filter(|&k| nearest(&plan.ways[k].line, p).distance(p) < 0.2).collect();
            let ways = || meet.iter().map(|&k| &plan.ways[k]).filter(|w| w.name.is_some() || here(w.district));
            let (r, walk) = ways().fold((0.0, 0.0), |(r, walk), w| (w.half.max(r), Manner::of(&DISTRICTS[w.district]).walk.max(walk)));
            if walk <= 0.0 {
                continue;
            }
            const N: usize = 48;
            let ray = |i: usize| DVec2::from_angle(-std::f64::consts::TAU * i as f64 / N as f64);
            let open: Vec<bool> = (0..N).map(|i| {
                let q = p + ray(i) * (r + walk * 0.5);
                ways().all(|w| nearest(&w.line, q).distance(p) < 0.2) && ![0.3, walk * 0.5, walk + 0.4].iter().any(|a| taken(p + ray(i) * (r + a), &|k| meet.contains(&k)))
            }).collect();
            let Some(start) = open.iter().position(|o| !o) else { continue };
            let mut i = 0;
            while i < N {
                let n = (i..N).take_while(|j| open[(start + j) % N]).count();
                if n > 0 {
                    // one step further on either side, under the straight pavements
                    let run: Vec<DVec2> = (0..n + 2).map(|j| p + ray((start + i + j + N - 1) % N) * r).collect();
                    self.band(s, &run, false, &[(0.0, -0.03), (0.02, 0.135), (walk, 0.175), (walk + 0.02, -0.4)], mat::SIDEWALK, &|a, t| (DVec2::new(a, t), 0.4));
                    self.bank(s, &run, false, walk, 1.0, 1.8);
                }
                i += n.max(1);
            }
        }
        s.once(&ends.done(), mat::SIDEWALK, DVec3::ZERO, 0.0);
        println!("{:.1} km of pavement along the edge of the city", long * 1e-3);
    }

    /// Stone flags over a whole place.
    fn court(&self, s: &mut Scene, rim: &[DVec2], middle: DVec2) {
        let mut ring = rim.to_vec();
        ring.push(ring[0]);
        let ring = fine(&ring, 6.0);
        let steps = (ring.iter().map(|p| p.distance(middle)).fold(0.0, f64::max) / 6.0).ceil().max(1.0) as u32;
        let mut m = Mesher::default();
        let mut last: Vec<u32> = Vec::new();
        for k in 0..=steps {
            let t = f64::from(k) / f64::from(steps);
            let ids: Vec<u32> = ring
                .iter()
                .map(|&p| {
                    let q = middle.lerp(p, t);
                    m.v(DVec3::new(q.x, self.floor(q) + 0.18, q.y), self.up(q), q, 0.4)
                })
                .collect();
            for i in 1..ids.len() {
                if !last.is_empty() {
                    m.quad([last[i - 1], last[i], ids[i], ids[i - 1]]);
                }
            }
            last = ids;
        }
        s.once(&m.done(), mat::SIDEWALK, DVec3::ZERO, 0.0);
    }

    /// Puts a kit with the middle of its front at `front`, looking along `yaw`.
    #[allow(clippy::too_many_arguments)]
    fn house(&self, s: &mut Scene, k: &Kit, front: DVec2, yaw: f64, foot: u32, district: usize, model: String, what: Use) {
        let (sn, cs) = yaw.sin_cos();
        let (ahead, right) = (DVec2::new(sn, cs), DVec2::new(cs, -sn));
        let middle = front - ahead * k.depth * 0.5;
        let y = [(0.0, 0.0), (-0.5, -0.5), (0.5, -0.5), (-0.5, 0.5), (0.5, 0.5)].map(|(a, b)| self.floor(middle + right * (a * k.width) + ahead * (b * k.depth)));
        let (lo, hi) = (y.iter().copied().fold(f64::MAX, f64::min), y.iter().copied().fold(f64::MIN, f64::max));
        let level = hi + 0.06;
        k.put(s, DVec3::new(front.x, level, front.y), yaw);
        self.book.borrow_mut().sites.push(Site { district: district as u8, what, model, at: middle.as_vec2(), size: DVec2::new(k.width, k.depth).as_vec2(), yaw: Some(yaw as f32), floors: k.floors });
        if level - lo > k.roots.max(0.05) {
            s.put(foot, DVec3::new(middle.x, lo - 0.6, middle.y), yaw, DVec3::new(k.width - 0.1, level - lo + 0.62, k.depth - 0.1), 0.0);
        }
    }

    /// Rows of houses along the sides of one block, whatever its shape. Returns how many.
    fn row(&self, s: &mut Scene, b: &Block, set: &Set, dice: &mut dyn FnMut() -> f64, trees: &mut Vec<(f64, f64, f64)>) -> usize {
        let d = &DISTRICTS[b.district];
        let n = b.lot.len();
        // sides of the block: lines without a sharp corner
        let dir = |i: usize| (b.lot[(i + 1) % n] - b.lot[i % n]).normalize_or(DVec2::X);
        let Some(first) = (0..n).find(|&i| dir((i + n - 1) % n).dot(dir(i)) < 0.86) else { return 0 };
        let mut sides: Vec<Vec<DVec2>> = Vec::new();
        for k in 0..n {
            let i = (first + k) % n;
            if k == 0 || dir((i + n - 1) % n).dot(dir(i)) < 0.86 {
                sides.push(vec![b.lot[i]]);
            }
            if let Some(l) = sides.last_mut() {
                l.push(b.lot[(i + 1) % n]);
            }
        }
        sides.sort_by(|p, q| Walk::new(q).long.total_cmp(&Walk::new(p).long));
        let mut stands: Vec<Rect> = Vec::new();
        // stretches of a lane without a house: its line, from and to
        let mut yards: Vec<(Vec<DVec2>, f64, f64)> = Vec::new();
        let terraces = dice() < 0.28;
        for side in &sides {
            let way = Walk::new(side);
            // shops only where the main street passes
            let middle = way.at(way.long * 0.5);
            let main = streets().ways.iter().filter(|w| w.name.is_some()).any(|w| w.line.windows(2).any(|l| {
                let t = ((middle - l[0]).dot(l[1] - l[0]) / (l[1] - l[0]).length_squared()).clamp(0.0, 1.0);
                l[0].lerp(l[1], t).distance(middle) < w.half + 9.0
            }));
            let far = !set.outer.is_empty() && !main;
            let look = set.look;
            let (kits, setback, gap) = if far { (&set.outer, 7.5, [3.5, 7.0]) } else { (&set.inner, look.setback, look.gap) };
            // a block of brick terraces, or one of tall houses: streets were built by one hand at a time
            let kits = if d.quarter == Quarter::OldEurope { if terraces { &kits[11..] } else { &kits[..11] } } else { &kits[..] };
            let slim = kits.iter().map(|k| k.width).fold(f64::MAX, f64::min);
            let (mut t, mut last) = (0.0, usize::MAX);
            let lanes = look.paving == LAND && b.walk <= 0.0 && setback == 0.0;
            let (mut open_from, mut misses) = (0.0, 0u32);
            while way.long - t > slim {
                let at_corner = t == 0.0 && !set.corners.is_empty();
                let of = if at_corner { &set.corners[..] } else { kits };
                let mut i = (dice() * of.len() as f64) as usize % of.len();
                if i == last && !at_corner {
                    i = (i + 1) % of.len();
                }
                // the last lot takes whatever still fits
                let room = way.long - t;
                if of[i].width > room {
                    match (0..kits.len()).filter(|&k| kits[k].width <= room).max_by(|&a, &b| kits[a].width.total_cmp(&kits[b].width)) {
                        Some(k) if !at_corner => i = k,
                        _ => break,
                    }
                }
                // where the row behind leaves little room, the shallowest house that is not the last one
                if lanes && !at_corner && misses % 2 == 1 {
                    i = (0..kits.len()).filter(|&k| k != last && kits[k].width <= room).min_by(|&a, &b| kits[a].depth.total_cmp(&kits[b].depth)).unwrap_or(i);
                }
                let k = &of[i];
                let (a, c) = (way.at(t), way.at(t + k.width));
                let along = (c - a).normalize_or(DVec2::X);
                let out = -left(along);
                let yaw = out.x.atan2(out.y) + (dice() - 0.5) * 2.0 * look.crooked;
                let ahead = DVec2::new(yaw.sin(), yaw.cos());
                let back = if at_corner { 0.0 } else { setback * (0.85 + 0.3 * dice()) };
                let front = (a + c) * 0.5 - out * back;
                let own: Rect = (front - ahead * k.depth * 0.5, DVec2::new(ahead.y, -ahead.x), DVec2::new(k.width, k.depth) * 0.5);
                let good = corners(&own, 0.45).iter().all(|&p| holds(&b.lot, p) && self.free(p)) && !stands.iter().any(|o| overlap(o, &own));
                if !good {
                    t += if lanes { 0.85 } else { 1.7 };
                    misses += 1;
                    continue;
                }
                misses = 0;
                if lanes {
                    yards.push((side.clone(), open_from, t));
                    open_from = t + k.width;
                }
                let kind = if at_corner { lots::Set::Corner } else if far { lots::Set::Outskirts } else { lots::Set::Row };
                let i = if terraces && d.quarter == Quarter::OldEurope { i + 11 } else { i };
                let model = format!("{:?} {:?} {i}", d.quarter, kind).to_lowercase();
                self.house(s, k, front, yaw, set.foot, b.district, model, lots::house_use(d.quarter, kind, i, k.floors, front));
                stands.push(own);
                if setback > 5.0 {
                    for _ in 0..2 {
                        let p = front - out * (k.depth + 4.0 + 7.0 * dice()) + along * (dice() - 0.5) * k.width;
                        if holds(&b.lot, p) && self.free(p) && dice() < 0.8 {
                            trees.push((p.x, p.y, 0.45 + 0.5 * dice()));
                        }
                    }
                }
                t += k.width + gap[0] + (gap[1] - gap[0]) * dice();
                last = i;
            }
            if lanes {
                yards.push((side.clone(), open_from, way.long));
            }
        }
        self.yard_walls(s, b, &yards, &stands, set.foot, dice, trees);
        // no tree in a living room
        trees.retain(|&(x, z, _)| !stands.iter().any(|r| { let q = DVec2::new(x, z) - r.0; q.dot(r.1).abs() < r.2.x + 2.0 && q.dot(left(r.1)).abs() < r.2.y + 1.0 }));
        stands.len()
    }

    /// Walls along the lanes where no house stands, so that a lane stays a lane. Behind the wider
    /// ones a tree looks over; a few stretches fell down or have a way in.
    #[allow(clippy::too_many_arguments)]
    fn yard_walls(&self, s: &mut Scene, b: &Block, yards: &[(Vec<DVec2>, f64, f64)], stands: &[Rect], wall: u32, dice: &mut dyn FnMut() -> f64, trees: &mut Vec<(f64, f64, f64)>) {
        for (line, from, to) in yards {
            let long = to - from;
            if long < 0.35 {
                continue;
            }
            let way = Walk::new(line);
            let n = (long / 2.4).ceil() as u32;
            let gate = if long > 5.0 { (dice() * f64::from(n)) as u32 } else { u32::MAX };
            let tall = 2.3 + 1.1 * dice();
            for i in (0..n).filter(|i| *i != gate) {
                let (a, c) = (way.at(from + long * f64::from(i) / f64::from(n)), way.at(from + long * f64::from(i + 1) / f64::from(n)));
                let along = (c - a).normalize_or(DVec2::X);
                // in line with the fronts of the houses, which stand back by their steps
                let p = (a + c) * 0.5 + left(along) * (1.35 + 0.08 * dice());
                let taken = stands.iter().any(|r| { let q = p - r.0; q.dot(r.1).abs() < r.2.x - 0.1 && q.dot(left(r.1)).abs() < r.2.y - 0.1 });
                if taken || !holds(&b.lot, p) || !self.free(p) {
                    continue;
                }
                let ends = [a, p, c].map(|q| self.floor(q));
                let (lo, hi) = (ends.iter().copied().fold(f64::MAX, f64::min), ends.iter().copied().fold(f64::MIN, f64::max));
                let yaw = (-along.y).atan2(along.x) + 0.03 * (dice() - 0.5);
                s.put(wall, DVec3::new(p.x, lo - 0.5, p.y), yaw, DVec3::new(a.distance(c) + 0.12, hi - lo + 0.5 + tall + 0.35 * dice(), 0.42), 0.0);
            }
            if long > 4.0 {
                let p = way.at(from + long * 0.5);
                let q = way.at((from + long * 0.5 + 0.5).min(way.long));
                let p = p + left((q - p).normalize_or(DVec2::X)) * (4.0 + 2.0 * dice());
                if holds(&b.lot, p) && self.free(p) {
                    trees.push((p.x, p.y, 0.35 + 0.3 * dice()));
                }
            }
        }
    }

    /// Trees along the kerbs, and in the parks.
    fn green(&self, b: &Block, every: f64, dice: &mut dyn FnMut() -> f64, trees: &mut Vec<(f64, f64, f64)>) {
        if every > 0.0 && b.walk > 2.5 {
            let mut ring = b.kerb.clone();
            ring.push(ring[0]);
            let way = Walk::new(&ring);
            for i in 0..(way.long / every) as u32 {
                let t = (f64::from(i) + 0.3 + 0.4 * dice()) * every;
                let (p, q) = (way.at(t), way.at((t + 0.5).min(way.long)));
                let p = p + left((q - p).normalize_or(DVec2::X)) * 1.0;
                if self.free(p) && dice() < 0.85 {
                    trees.push((p.x, p.y, 0.55 + 0.35 * dice()));
                }
            }
        }
        if b.what == Ground::Park && b.lot.len() > 2 {
            let (lo, hi) = (b.lot.iter().fold(DVec2::MAX, |a, &p| a.min(p)), b.lot.iter().fold(DVec2::MIN, |a, &p| a.max(p)));
            let n = ((hi - lo) / 9.0).ceil().as_ivec2();
            for (j, i) in (0..n.y).flat_map(|j| (0..n.x).map(move |i| (j, i))) {
                let p = lo + (DVec2::new(f64::from(i), f64::from(j)) + DVec2::new(dice(), dice())) * 9.0;
                // clearings between the groups of trees
                let open = (p.x / 23.0).sin() * (p.y / 19.0 + 1.0).cos() > 0.25;
                if holds(&b.lot, p) && !open && dice() < 0.75 {
                    trees.push((p.x, p.y, 0.55 + 0.6 * dice()));
                }
            }
        }
    }
}

/// Old trees in the yards behind the houses, `deep` metres in from the street line.
fn gardens(b: &Block, deep: f64, dice: &mut dyn FnMut() -> f64, trees: &mut Vec<(f64, f64, f64)>) {
    let (lo, hi) = (b.lot.iter().fold(DVec2::MAX, |a, &p| a.min(p)), b.lot.iter().fold(DVec2::MIN, |a, &p| a.max(p)));
    let n = ((hi - lo) / 7.5).ceil().as_ivec2();
    for (j, i) in (0..n.y).flat_map(|j| (0..n.x).map(move |i| (j, i))) {
        let p = lo + (DVec2::new(f64::from(i), f64::from(j)) + DVec2::new(dice(), dice())) * 7.5;
        let far = (0..b.lot.len()).all(|k| {
            let (a, c) = (b.lot[k], b.lot[(k + 1) % b.lot.len()]);
            let on = a + (c - a) * ((p - a).dot(c - a) / (c - a).length_squared().max(1e-9)).clamp(0.0, 1.0);
            on.distance(p) > deep
        });
        if far && holds(&b.lot, p) && dice() < 0.6 {
            trees.push((p.x, p.y, 0.40 + 0.45 * dice()));
        }
    }
}

/// Joins the ends of a few streets to the nearest paved road of the island. Gives the points
/// the new roads run over.
pub fn join(isla: &Isla, book: &RefCell<Draft>, s: &mut Scene, ends: &[(DVec2, DVec2)], most: usize, wide: f64) -> Vec<DVec2> {
    let mut found: Vec<(f64, DVec2, DVec2, DVec3)> = Vec::new();
    for &(p, out) in ends {
        let near = isla
            .map
            .land
            .routes
            .iter()
            .filter(|r| r.spec.half_width_m > 4.0)
            .flat_map(|r| r.stations.iter().step_by(4).filter(|c| !c.bridge).map(move |c| (c, r.spec.half_width_m)))
            .map(|(c, wide)| {
                let q = DVec2::new(f64::from(c.center.x), f64::from(c.center.z));
                let to = (p - q).normalize_or(DVec2::X) * (f64::from(wide) - 1.0);
                (q + to, f64::from(c.center.y))
            })
            .map(|(q, y)| (p.distance(q) * (1.7 - out.dot((q - p).normalize_or_zero())), q, y))
            .min_by(|a, b| a.0.total_cmp(&b.0));
        if let Some((far, q, y)) = near {
            found.push((far, p, out, DVec3::new(q.x, y, q.y)));
        }
    }
    found.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut used: Vec<(f64, DVec2, DVec2, DVec3)> = Vec::new();
    for f in found {
        if used.len() < most && f.1.distance(f.3.xz()) < 420.0 && used.iter().all(|u| u.1.distance(f.1) > 130.0 && u.3.xz().distance(f.3.xz()) > 60.0) {
            used.push(f);
        }
    }
    let mut under = Vec::new();
    for (_, p, out, q) in used {
        let long = p.distance(q.xz());
        let bend = p + out * long * 0.45;
        let n = (long / 3.0).ceil() as u32;
        let mut m = Mesher::default();
        let mut last: Vec<u32> = Vec::new();
        let on = |t: f64| p * (1.0 - t).powi(2) + bend * 2.0 * t * (1.0 - t) + q.xz() * t * t;
            let mut along = 0.0;
        let first = under.len();
        for i in 0..=n {
            let t = f64::from(i) / f64::from(n);
            let c = on(t);
            let dir = (on((t + 0.01).min(1.0)) - on((t - 0.01).max(0.0))).normalize_or(DVec2::X);
            let side = DVec2::new(-dir.y, dir.x);
            // level across, lifted off the coarse ground, and at the end as high as the road it meets
            let rise = |a: f64| high(isla, c + side * a);
            let own = rise(0.0).max(rise(-wide)).max(rise(wide)) + 0.12;
            let y = own + (q.y + 0.07 - own) * ((t - 0.8) / 0.2).clamp(0.0, 1.0);
            let ids: Vec<u32> = [(-wide - 1.8, -1.5), (-wide, 0.0), (0.0, 0.08), (wide, 0.0), (wide + 1.8, -1.5)]
                .iter()
                .map(|&(a, up)| {
                    let w = c + side * a;
                    m.v(DVec3::new(w.x, y + up, w.y), DVec3::Y, DVec2::new(a, along), 0.3)
                })
                .collect();
            for k in 1..ids.len() {
                if !last.is_empty() {
                    m.quad([last[k - 1], last[k], ids[k], ids[k - 1]]);
                }
            }
            last = ids;
            along += long / f64::from(n);
            under.push(c);
        }
        s.once(&m.done(), mat::ASPHALT, DVec3::ZERO, 0.0);
        let number = book.borrow().streets.iter().filter(|s| s.name.starts_with("Enlace")).count() + 1;
        book.borrow_mut().streets.push(Street { name: format!("Enlace {number}"), line: lots::narrow(&under[first..]), width: (wide * 2.0) as f32, limit_kmh: 50, walk: true });
    }
    under
}

/// Colours of the painted ladies and their neighbours, by the scheme and role in the tint.
fn ladies(stuff: Stuff, tint: f32) -> Skin {
    const BODY: [[f32; 3]; 16] = [
        [0.70, 0.68, 0.62], [0.36, 0.48, 0.30], [0.24, 0.40, 0.62], [0.82, 0.47, 0.55], [0.80, 0.68, 0.34], [0.45, 0.33, 0.58], [0.26, 0.50, 0.52], [0.62, 0.30, 0.24],
        [0.55, 0.60, 0.46], [0.72, 0.56, 0.36], [0.30, 0.36, 0.48], [0.66, 0.62, 0.52], [0.42, 0.20, 0.22], [0.48, 0.58, 0.64], [0.74, 0.66, 0.50], [0.33, 0.42, 0.33],
    ];
    const ACCENT: [[f32; 3]; 16] = [
        [0.10, 0.12, 0.10], [0.08, 0.16, 0.08], [0.04, 0.07, 0.17], [0.30, 0.06, 0.12], [0.30, 0.13, 0.05], [0.14, 0.06, 0.20], [0.04, 0.14, 0.15], [0.08, 0.12, 0.10],
        [0.24, 0.07, 0.06], [0.08, 0.14, 0.10], [0.30, 0.10, 0.06], [0.06, 0.10, 0.20], [0.10, 0.12, 0.08], [0.06, 0.08, 0.14], [0.20, 0.08, 0.06], [0.20, 0.10, 0.04],
    ];
    const SHINGLE: [[f32; 3]; 16] = [
        [0.60, 0.58, 0.52], [0.62, 0.55, 0.30], [0.56, 0.60, 0.70], [0.62, 0.26, 0.36], [0.42, 0.56, 0.38], [0.62, 0.50, 0.70], [0.70, 0.52, 0.30], [0.80, 0.66, 0.40],
        [0.70, 0.62, 0.40], [0.40, 0.30, 0.22], [0.60, 0.50, 0.30], [0.40, 0.46, 0.36], [0.66, 0.56, 0.40], [0.30, 0.38, 0.50], [0.50, 0.30, 0.24], [0.62, 0.56, 0.36],
    ];
    let k = ((tint + 0.1) / 8.0).floor().clamp(0.0, 15.0) as usize;
    let role = (tint + 0.1).floor() as i32 - 8 * k as i32;
    match stuff {
        Stuff::Glass => Skin::Own(mat::GLASS, 0.0),
        Stuff::PaintedWood => {
            let (b, a) = (Vec3::from(BODY[k]), Vec3::from(ACCENT[k]));
            let c = match role {
                0 => b,
                1 => Vec3::new(0.84, 0.80, 0.68),
                2 => a,
                3 => Vec3::from(SHINGLE[k]),
                4 => a * 0.8 + Vec3::new(0.05, 0.03, 0.02),
                5 => b.lerp(Vec3::new(0.55, 0.52, 0.46), 0.5),
                6 => Vec3::splat(0.13),
                _ => b * 0.78,
            };
            Skin::Colour(c.to_array(), Kind::Paint)
        }
        // the boards under the roof felt; from afar the two are one surface
        Stuff::Timber => Skin::Colour([0.12, 0.112, 0.105], Kind::Shingles),
        Stuff::Slate => Skin::Colour([0.11, 0.108, 0.105], Kind::Shingles),
        Stuff::Lead | Stuff::Zinc => Skin::Colour([0.24, 0.25, 0.26], Kind::Metal),
        Stuff::Bronze => Skin::Colour([0.40, 0.27, 0.10], Kind::Metal),
        Stuff::CastIron | Stuff::WroughtIron => Skin::Colour([0.03, 0.03, 0.032], Kind::Metal),
        Stuff::Brick => Skin::Colour([0.30, 0.11, 0.07], Kind::Brick),
        _ => Skin::Colour([0.42, 0.40, 0.37], Kind::Ground),
    }
}

/// Lime stone, zinc roofs, white joinery and grey-green shutters of Paris, London and Berlin.
fn europe(stuff: Stuff, tint: f32) -> Skin {
    match stuff {
        Stuff::PaintedWood => Skin::Colour([0.62, 0.61, 0.57], Kind::Paint),
        Stuff::Stucco | Stuff::Plaster => Skin::Colour([0.58, 0.52, 0.41], Kind::Rear),
        Stuff::Timber => Skin::Colour([0.05, 0.10, 0.08], Kind::Paint),
        Stuff::Zinc | Stuff::Lead => Skin::Colour([0.27, 0.30, 0.33], Kind::Metal),
        Stuff::Slate => Skin::Colour([0.11, 0.12, 0.14], Kind::Shingles),
        Stuff::Terracotta => Skin::Colour([0.42, 0.17, 0.09], Kind::Paint),
        Stuff::Brick => Skin::Colour([0.33, 0.14, 0.09], Kind::Brick),
        Stuff::PaintedSteel => Skin::Colour([0.155, 0.105, 0.070], Kind::Metal),
        s => Skin::Own(city::material(s), tint),
    }
}

/// Weathered stone and lime washes of the avenues, and what covers their roofs: every house has
/// its own of both.
fn avenue(stuff: Stuff, tint: f32, k: usize) -> Skin {
    const WALL: [[f32; 3]; 11] = [
        [0.42, 0.37, 0.28], [0.33, 0.30, 0.25], [0.44, 0.31, 0.17], [0.46, 0.42, 0.34], [0.37, 0.32, 0.24], [0.40, 0.25, 0.19], [0.29, 0.27, 0.23], [0.45, 0.40, 0.29], [0.38, 0.35, 0.30], [0.36, 0.38, 0.33], [0.43, 0.35, 0.24],
    ];
    match stuff {
        Stuff::Limestone | Stuff::Stucco => Skin::Colour(WALL[k % 11], Kind::Paint),
        Stuff::Plaster => Skin::Colour(WALL[k % 11].map(|c| c * 0.86), Kind::Rear),
        // zinc gone grey, copper-brown or slate; clay tiles on the plastered houses
        Stuff::Zinc | Stuff::Lead if k % 4 == 2 => Skin::Colour([0.27, 0.105, 0.055], Kind::Shingles),
        Stuff::Zinc | Stuff::Lead => Skin::Colour([[0.105, 0.120, 0.140], [0.145, 0.155, 0.165], [0.075, 0.080, 0.092], [0.125, 0.115, 0.105]][k % 4], Kind::Metal),
        s => europe(s, tint),
    }
}

/// The brick, slate and white joinery of a London terrace, by the townhouse's own materials.
fn london(material: u32, a: f32, k: u32) -> Skin {
    use crate::house::mat as own;
    match material {
        own::BRICK | own::MORTAR | own::RUBBED => Skin::Colour([[0.30, 0.135, 0.085], [0.40, 0.30, 0.18], [0.24, 0.115, 0.085], [0.34, 0.20, 0.12]][k as usize % 4], Kind::Brick),
        own::SLATE => Skin::Colour([0.10, 0.108, 0.125], Kind::Shingles),
        own::STONE | own::PAVING | own::SETT => Skin::Colour([0.55, 0.51, 0.43], Kind::Paint),
        own::JOINERY => Skin::Colour([0.66, 0.65, 0.60], Kind::Paint),
        own::DOOR => Skin::Colour([[0.02, 0.05, 0.10], [0.16, 0.02, 0.02], [0.02, 0.06, 0.04], [0.02, 0.02, 0.022]][(k as usize + a as usize) % 4], Kind::Paint),
        own::GLASS => Skin::Own(mat::GLASS, 0.0),
        own::IRON => Skin::Colour([0.02, 0.02, 0.022], Kind::Metal),
        own::LEAD => Skin::Colour([0.24, 0.25, 0.27], Kind::Metal),
        own::BRASS => Skin::Colour([0.45, 0.30, 0.11], Kind::Metal),
        own::CLAY => Skin::Colour([0.42, 0.17, 0.09], Kind::Paint),
        own::TIMBER => Skin::Colour([0.24, 0.15, 0.09], Kind::Paint),
        _ => Skin::Colour([0.05, 0.05, 0.05], Kind::Paint),
    }
}

/// The ochre and burnt orange of the fair of 1915.
fn fair(stuff: Stuff, tint: f32) -> Skin {
    match stuff {
        Stuff::Concrete | Stuff::Stucco | Stuff::Plaster => Skin::Colour([0.50, 0.36, 0.22], Kind::Paint),
        Stuff::Travertine | Stuff::Limestone | Stuff::Sandstone | Stuff::Marble => Skin::Colour([0.55, 0.42, 0.28], Kind::Paint),
        Stuff::Terracotta => Skin::Colour([0.45, 0.19, 0.09], Kind::Paint),
        s => europe(s, tint),
    }
}

/// Lime plaster, cedar and green tiles of Morocco; blue and turquoise tiles of the great mosques.
fn south(stuff: Stuff, tint: f32) -> Skin {
    match stuff {
        Stuff::Plaster | Stuff::Stucco => Skin::Colour(
            match (tint + 0.5) as i32 {
                1 => [0.70, 0.60, 0.45],
                2 => [0.62, 0.35, 0.25],
                _ => [0.74, 0.71, 0.65],
            },
            Kind::Paint,
        ),
        Stuff::Adobe | Stuff::Earth => Skin::Colour([0.47, 0.27, 0.17], Kind::Paint),
        Stuff::Brick => Skin::Colour([0.50, 0.33, 0.21], Kind::Brick),
        Stuff::Sandstone => Skin::Colour([0.55, 0.38, 0.26], Kind::Paint),
        Stuff::GlazedTile => Skin::Colour([[0.035, 0.24, 0.30], [0.05, 0.13, 0.36], [0.06, 0.33, 0.36], [0.05, 0.26, 0.13]][(tint.abs() * 3.0) as usize % 4], Kind::Paint),
        Stuff::Terracotta => Skin::Colour([0.07, 0.26, 0.13], Kind::Shingles),
        Stuff::PaintedWood | Stuff::Timber => Skin::Colour([0.24, 0.13, 0.07], Kind::Paint),
        Stuff::Lead => Skin::Colour([0.30, 0.32, 0.34], Kind::Metal),
        Stuff::Cloth => Skin::Colour([0.42, 0.10, 0.06], Kind::Paint),
        s => Skin::Own(city::material(s), tint),
    }
}

/// Lime washes of a Moroccan town: white, cream, ochre and the pink earth of Marrakech.
/// A house of the Medina, painted its own way: the lane side washed anew, the sides left to the
/// weather, what was added on top in whatever was at hand.
fn medina(stuff: Stuff, tint: f32, k: usize) -> Skin {
    const FRONTS: [[f32; 3]; 6] = [[0.76, 0.73, 0.66], [0.72, 0.60, 0.43], [0.64, 0.37, 0.25], [0.70, 0.50, 0.36], [0.74, 0.70, 0.58], [0.40, 0.52, 0.62]];
    const WOODS: [[f32; 3]; 5] = [[0.05, 0.22, 0.26], [0.07, 0.24, 0.13], [0.22, 0.12, 0.06], [0.08, 0.17, 0.36], [0.30, 0.17, 0.08]];
    const CLOTHS: [[f32; 3]; 6] = [[0.44, 0.07, 0.05], [0.66, 0.63, 0.56], [0.09, 0.15, 0.34], [0.62, 0.38, 0.06], [0.16, 0.30, 0.16], [0.50, 0.20, 0.28]];
    const SIDES: [[f32; 3]; 6] = [[0.66, 0.47, 0.30], [0.58, 0.30, 0.19], [0.70, 0.63, 0.50], [0.47, 0.34, 0.23], [0.72, 0.52, 0.36], [0.55, 0.45, 0.35]];
    let own = SIDES[(k * 5 + 1) % 6];
    match stuff {
        Stuff::Plaster | Stuff::Stucco => Skin::Colour(
            if tint == FRONT { FRONTS[(k * 5 + 2) % 6] } else if tint == ADDED { [own, [0.52, 0.47, 0.40], FRONTS[(k + 1) % 5]][k % 3] } else { own },
            Kind::Lime,
        ),
        Stuff::Adobe => Skin::Colour([0.46, 0.33, 0.23], Kind::Lime),
        Stuff::PaintedWood if tint == SHUTTER => Skin::Colour(WOODS[(k * 3 + 1) % 5], Kind::Paint),
        Stuff::Terracotta => Skin::Colour([0.40, 0.19, 0.10], Kind::Shingles),
        Stuff::Cloth => Skin::Colour(CLOTHS[(tint as usize + k) % 6], Kind::Paint),
        Stuff::Steel => Skin::Colour([0.35, 0.35, 0.36], Kind::Metal),
        Stuff::Lead => Skin::Colour([0.62, 0.62, 0.60], Kind::Paint),
        own => south(own, tint),
    }
}
/// A whole wooden or brick house of `foreplay-homestead`, as seen from the street.
fn homestead(brief: &HouseBrief) -> Loose {
    let clay = [[0.30, 0.115, 0.075], [0.24, 0.10, 0.075], [0.40, 0.25, 0.15], [0.21, 0.125, 0.09], [0.50, 0.44, 0.34], [0.33, 0.15, 0.09]][(brief.seed / 3) as usize % 6];
    let b = plan::house(brief);
    let (lo, hi, _) = b.extent();
    let m = dress(&b, &DressOptions { structure: false, furniture: false, yard: false, plants: false, grass: 0.0, age: 0.35 });
    Loose::of_house(&m, DVec2::from(lo), DVec2::from(hi), 0.025, LIGHT, clay).floors(b.storeys.len())
}

fn bent(mut m: BuildingModel, name: &str, year: i32) -> BuildingModel {
    m.never_flat(name, year);
    m
}

type SkinOf = fn(Stuff, f32) -> Skin;

/// Makes the houses of one kind of district.
fn set(s: &mut Scene, quarter: Quarter) -> Res<Set> {
    let before = s.protos.len();
    let base = Look { paving: mat::ASPHALT, ground: [0.55, 0.12], gap: [0.0, 0.0], setback: 0.0, crooked: 0.0, trees: 0.0 };
    let mut corners: Vec<Job> = Vec::new();
    let mut kits: Vec<Job> = Vec::new();
    let mut outer: Vec<Job> = Vec::new();
    let look = match quarter {
        Quarter::SanFrancisco => {
            for (k, style) in [RowStyle::QueenAnne, RowStyle::Italianate, RowStyle::Stick, RowStyle::QueenAnneTower].into_iter().cycle().take(14).enumerate() {
                let spec = RowHouseSpec { mirror: k % 3 == 1, storeys: if k % 5 == 3 { 3 } else { 2 }, garage: k % 4 == 1, setback: 2.6, ..RowHouseSpec::new(style, 100 + 37 * k as u64) };
                kits.push(Box::new(move || {
                    let m = bent(row_house(&spec)?, &format!("row house {k}"), 1890);
                    Ok(Loose::of_model(&m, 0.02, LIGHT, &|stuff, tint| ladies(stuff, tint % 8.0 + 8.0 * ((k * 5 + 3) % 16) as f32)))
                }));
            }
            for k in 0..4 {
                let style = [RowStyle::Italianate, RowStyle::QueenAnne, RowStyle::Stick, RowStyle::Italianate][k];
                corners.push(Box::new(move || {
                    let m = bent(row_house(&RowHouseSpec { storeys: 3, corner: true, ..RowHouseSpec::over_shop(style, 900 + 11 * k as u64) })?, &format!("corner shop {k}"), 1895);
                    Ok(Loose::of_model(&m, 0.02, LIGHT, &|stuff, tint| ladies(stuff, tint % 8.0 + 8.0 * [9, 4, 13, 6][k] as f32)))
                }));
            }
            Look { gap: [0.05, 0.35], trees: 17.0, ..base }
        }
        Quarter::OldEurope => {
            for k in 0..11u32 {
                let f = |i: u32| f64::from(unit(k * 13 + i));
                let bays = 3 + (k * 5) % 5;
                let spec = HaussmannSpec {
                    bays,
                    bay: 2.45 + 0.55 * f(1),
                    depth: 13.0,
                    storeys: [3.7 + 0.6 * f(2), 2.5 + 0.4 * f(3), 3.0 + 0.5 * f(4), 2.8 + 0.3 * f(5), 2.7 + 0.3 * f(6), 2.6 + 0.25 * f(7)],
                    door: Some(k % bays),
                    attic_dormers: k % 3 == 0,
                    bare: [true, true],
                    seed: 40 + k,
                    // plastered houses between the stone ones
                    stuff: if k % 4 == 2 { Stuff::Stucco } else { Stuff::Limestone },
                    ..Default::default()
                };
                kits.push(Box::new(move || Ok(Loose::of_model(&bent(haussmann(&spec).map_err(|e| e.to_string())?, &format!("haussmann {k}"), 1865), 0.025, LIGHT, &|stuff, tint| avenue(stuff, tint, k as usize)))));
            }
            // the brick townhouses of London, three together as they were built
            for k in 0..4u32 {
                kits.push(Box::new(move || {
                    let mut o = Scene::default();
                    let shared = Shared::new(&mut o);
                    let mut x = 0.0;
                    for i in 0..3 {
                        let own = k * 3 + i;
                        let h = House { x0: x, modules: 18, bays: vec![1.25, 3.145, 5.04], door_bay: [0, 2, 0, 1][k as usize], up: 0.0, tint: (own % 3) as f32, seed: 500 + 97 * u64::from(own) };
                        house::build(&mut o, &shared, &h).map_err(|e| e.to_string())?;
                        x += h.width();
                    }
                    Ok(Loose::of_scene(&o, 0.0, x, 0.03, 2 * LIGHT, &|material, a| london(material, a, k)).floors(4))
                }));
            }
            Look { ground: [0.85, 0.05], trees: 11.0, ..base }
        }
        Quarter::Medina | Quarter::Mosques => {
            for k in 0..12u64 {
                let f = |i: u32| f64::from(unit(k as u32 * 17 + i));
                let spec = RiadSpec { seed: 5 + k, court: 4.45 + 2.3 * f(1), room: 2.4 + 0.6 * f(2), ground_storey: 3.9 + 1.9 * f(3), upper_storey: 2.9 + 1.3 * f(4), door: 2.2, furnished: false, grown: true, roots: 6.0, ..Default::default() };
                kits.push(Box::new(move || Ok(Loose::of_model(&bent(fes_riad(&spec).map_err(|e| e.to_string())?, &format!("riad {k}"), 1350), 0.02, 2 * LIGHT, &|stuff, tint| medina(stuff, tint, k as usize)).roots(6.0))));
            }
            Look { paving: LAND, ground: [0.0, 0.8], gap: [-0.25, 0.3], crooked: 0.04, ..base }
        }
        Quarter::MainStreet => {
            for k in 0..8 {
                let brief = HouseBrief { seed: 11 + k, width: [7.4, 8.6, 7.0, 9.1][k as usize % 4], mirror: k % 3 == 0, ..HouseBrief::new(HouseForm::Shop) };
                kits.push(Box::new(move || Ok(homestead(&brief))));
            }
            for k in 0..8 {
                let form = [HouseForm::Victorian, HouseForm::Colonial, HouseForm::Victorian, HouseForm::Victorian][k % 4];
                let brief = HouseBrief { seed: 101 + 7 * k as u64, mirror: k % 2 == 1, garage: 0, ..HouseBrief::new(form) };
                outer.push(Box::new(move || Ok(homestead(&brief))));
            }
            Look { ground: [0.6, 0.12], gap: [0.05, 0.3], trees: 14.0, ..base }
        }
        Quarter::Suburb | Quarter::BeachTown | Quarter::Farms => {
            let forms: &[HouseForm] = match quarter {
                Quarter::Suburb => &[HouseForm::Colonial, HouseForm::Ranch, HouseForm::Victorian],
                Quarter::BeachTown => &[HouseForm::Ranch, HouseForm::Colonial],
                _ => &[HouseForm::Victorian],
            };
            let kinds = if quarter == Quarter::Farms { 4 } else { 10 };
            for k in 0..kinds {
                let brief = HouseBrief { seed: 3 + 7 * k as u64, mirror: k % 2 == 1, ..HouseBrief::new(forms[k % forms.len()]) };
                kits.push(Box::new(move || Ok(homestead(&brief))));
            }
            match quarter {
                Quarter::Suburb => Look { ground: [0.75, 0.0], gap: [5.0, 9.0], setback: 9.0, crooked: 0.05, trees: 15.0, ..base },
                Quarter::BeachTown => Look { ground: [0.3, 0.3], gap: [4.0, 9.0], setback: 6.0, crooked: 0.06, ..base },
                _ => Look { paving: LAND, ground: [0.6, 0.1], gap: [90.0, 150.0], setback: 26.0, crooked: 0.4, ..base },
            }
        }
        Quarter::NewYork => base,
    };
    let foot = match quarter {
        Quarter::Medina | Quarter::Mosques => foot(s, [0.60, 0.44, 0.30], Kind::Lime),
        Quarter::OldEurope => foot(s, [0.46, 0.42, 0.34], Kind::Paint),
        Quarter::MainStreet | Quarter::Suburb => foot(s, [0.25, 0.13, 0.095], Kind::Brick),
        _ => foot(s, [0.33, 0.31, 0.28], Kind::Paint),
    };
    let (inner, corners, outer) = (make(s, &kits)?, make(s, &corners)?, make(s, &outer)?);
    let weight = s.protos[before..].iter().flat_map(|p| &p.lods).map(|l| l.vertices.len()).sum::<usize>() as f64 * 1e-6;
    let t: usize = inner.iter().map(|k| k.triangles).sum();
    println!("{quarter:?}: {} kinds of house, {} triangles a kind; {weight:.1} million points in all", inner.len() + corners.len() + outer.len(), t / inner.len().max(1));
    Ok(Set { look, inner, corners, outer, foot })
}

/// Detail kept of a landmark, metres, and its colours.
fn style(l: &Landmark) -> (f32, SkinOf) {
    let finest = match l.id {
        "log_cabin" => 0.01,
        "painted_ladies" => 0.015,
        "tighremt" | "caravan_camp" | "federal_hall" => 0.02,
        "sf_city_hall" | "eiffel_tower" => 0.05,
        "notre_dame" => 0.09,
        "st_pauls" => 0.07,
        "palace_of_fine_arts" | "reichstag" | "suleymaniye" | "shah_mosque" | "sutro_baths" => 0.06,
        _ => 0.03,
    };
    let skin: SkinOf = match l.id {
        "painted_ladies" => ladies,
        "palace_of_fine_arts" => fair,
        "koutoubia" | "tighremt" | "caravan_camp" | "suleymaniye" | "shah_mosque" => south,
        _ => europe,
    };
    (finest, skin)
}

/// Builds the city on the street plan, all but Midtown's towers. Gives the number of houses and
/// the points that the roads between the districts and the island's own run over.
pub fn all(s: &mut Scene, isla: &Isla, book: &RefCell<Draft>, only: &dyn Fn(&District) -> bool) -> Res<(usize, Vec<DVec2>)> {
    let plan = streets();
    let here = |d: usize| only(&DISTRICTS[d]);
    let mut p = Place { isla, terraces: Vec::new(), book };

    // the large buildings first: the ground is filled up under them
    let plots: Vec<Plot> = plan.plots.iter().copied().filter(|q| here(q.district)).collect();
    let mut jobs: Vec<Job> = Vec::new();
    for q in &plots {
        let l = &LANDMARKS[q.landmark];
        let model = landmark(l.id).ok_or(l.id)?;
        let (finest, own) = style(l);
        jobs.push(Box::new(move || Ok(Loose::of_model(&model.build_far()?, finest, 400_000, &own))));
    }
    let built = make(s, &jobs)?;
    for (q, k) in plots.iter().zip(&built) {
        let l = &LANDMARKS[q.landmark];
        println!("  {}: {:.0} by {:.0} m on a plot of {:.0} by {:.0}, {} triangles", l.id, k.width, k.depth, q.half.x * 2.0, q.half.y * 2.0, k.triangles);
        let level = (0..=8).flat_map(|j| (0..=8).map(move |i| DVec2::new(f64::from(i), f64::from(j)) / 4.0 - 1.0)).map(|c| p.floor(q.world(DVec2::new(k.width, k.depth) * 0.5 * c))).fold(f64::MIN, f64::max);
        p.terraces.push((Plot { half: DVec2::new(k.width, k.depth) * 0.5 + 1.0, ..*q }, level + 0.1, l.clear + 16.0));
    }
    let stone = foot(s, [0.42, 0.39, 0.33], Kind::Paint);
    for (q, k) in plots.iter().zip(&built) {
        let l = &LANDMARKS[q.landmark];
        let front = q.world(DVec2::new(0.0, k.depth * 0.5));
        p.house(s, k, front, q.yaw, stone, q.district, l.id.to_owned(), lots::landmark_use(l.id));
        if l.paved {
            let h = q.half - Manner::of(&DISTRICTS[q.district]).walk;
            p.court(s, &[(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)].map(|(x, y)| q.world(h * DVec2::new(x, y))), q.at);
        }
    }

    // one set of houses for all districts of a kind
    let mut sets: HashMap<Quarter, Set> = HashMap::new();
    for (_, d) in DISTRICTS.iter().enumerate().filter(|(k, _)| here(*k)) {
        if !sets.contains_key(&d.quarter) {
            sets.insert(d.quarter, set(s, d.quarter)?);
        }
    }
    let look = |d: usize| sets.get(&DISTRICTS[d].quarter).map(|s| s.look);
    p.sheet(s, &|d| look(d).map_or([0.5, 0.2], |l| l.ground), &|d| look(d).is_some_and(|l| l.paving == LAND));
    p.roadways(s, &|d| look(d).map_or(mat::ASPHALT, |l| l.paving), &here);
    p.pavements(s, &here);
    p.rims(s, &here);

    let mut seed = 7919u32;
    let mut dice = move || {
        seed = seed.wrapping_add(1);
        f64::from(unit(seed))
    };
    let mut trees = Vec::new();
    let mut count = vec![0; DISTRICTS.len()];
    for b in plan.blocks.iter().filter(|b| here(b.district)) {
        let Some(set) = sets.get(&DISTRICTS[b.district].quarter) else { continue };
        let mut own = Vec::new();
        p.green(b, set.look.trees, &mut dice, &mut own);
        if b.what == Ground::Houses && b.lot.len() > 2 {
            count[b.district] += p.row(s, b, set, &mut dice, &mut own);
            if matches!(DISTRICTS[b.district].quarter, Quarter::OldEurope | Quarter::MainStreet) {
                gardens(b, 18.0, &mut dice, &mut own);
            }
        }
        trees.extend(own);
    }
    for (d, n) in count.iter().enumerate().filter(|(_, n)| **n > 0) {
        println!("  {}: {n} houses", DISTRICTS[d].name);
    }

    // names, and the ways out to the island's own roads
    let mut names: HashMap<(usize, bool, usize), usize> = HashMap::new();
    let mut ends: Vec<Vec<(DVec2, DVec2)>> = vec![Vec::new(); DISTRICTS.len()];
    for w in plan.ways.iter().filter(|w| w.name.is_some() || here(w.district)) {
        let d = &DISTRICTS[w.district];
        let name = w.name.map_or_else(
            || {
                let next = names.keys().filter(|k| (k.0, k.1) == (w.district, w.along)).count();
                lots::street_name(d.quarter, w.along, *names.entry((w.district, w.along, w.number)).or_insert(next))
            },
            str::to_owned,
        );
        book.borrow_mut().streets.push(Street { name, line: lots::narrow(&w.line), width: (w.half * 2.0) as f32, limit_kmh: if w.name.is_some() { 60 } else { lots::limit(d) }, walk: true });
        let n = w.line.len();
        if w.name.is_some() {
            for (a, b) in [(w.line[0], w.line[1]), (w.line[n - 1], w.line[n - 2])] {
                if plan.depth(a.as_vec2()) < 30.0 {
                    ends[0].push((a, (a - b).normalize_or(DVec2::X)));
                }
            }
        } else if matches!(d.quarter, Quarter::Farms | Quarter::BeachTown) {
            ends[w.district].extend(w.line.iter().map(|&p| (p, DVec2::ZERO)));
        }
    }
    let mut joined = Vec::new();
    for (d, e) in ends.iter().enumerate() {
        joined.extend(join(isla, book, s, e, if d == 0 { 12 } else { 3 }, if d == 0 { 5.0 } else { 3.2 }));
    }
    city::trees(s, &trees)?;
    println!("{} street trees", trees.len());
    Ok((count.iter().sum(), joined))
}
