// SPDX-License-Identifier: MPL-2.0
//! What stands on the island, as plain data: every building with its address, the streets as a
//! network, and the wild places as outlines. [`town`] reads it without growing the land.
//!
//! The list is written by whoever lays the city out (the `isla` example of
//! `foreplay-tessera-scatter`, view `lots`) through [`Draft`], so buildings and list agree.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::OnceLock;

use bevy_math::{IVec2, Vec2};
use serde::{Deserialize, Serialize};

use crate::{DISTRICTS, Isla, SIZE_M, smooth};

/// What a building or a place is for. The layout guesses; games may hand out others.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Use {
    House,
    Flats,
    Shop,
    Diner,
    Grocery,
    Bar,
    Office,
    Workshop,
    Clinic,
    Police,
    /// Any house of prayer.
    Church,
    College,
    Hotel,
    Park,
    Farm,
}

/// One building.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Lot {
    /// Stays the same as long as the building stands within the same four metres.
    pub id: u32,
    pub address: String,
    /// Index into [`DISTRICTS`].
    pub district: u8,
    pub what: Use,
    /// The recipe it is built by, such as `haussmann 3` or a landmark's id.
    pub model: String,
    /// Middle of the footprint, X and Z.
    pub at: Vec2,
    /// Width along the front and depth, metres.
    pub size: Vec2,
    /// Which way the front door looks: 0 is +Z, a quarter turn is +X.
    pub yaw: f32,
    pub floors: u8,
    /// Index into [`Town::roads`], and metres along its line to the front door.
    pub road: u32,
    pub along: f32,
}

impl Lot {
    /// Unit vector out of the front door.
    #[must_use]
    pub fn ahead(&self) -> Vec2 {
        Vec2::new(self.yaw.sin(), self.yaw.cos())
    }

    /// Middle of the front.
    #[must_use]
    pub fn door(&self) -> Vec2 {
        self.at + self.ahead() * self.size.y * 0.5
    }
}

/// A piece of road between two junctions.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Road {
    pub name: String,
    /// Indices into [`Town::junctions`]; the line runs from the first to the second.
    pub ends: [u32; 2],
    pub line: Vec<Vec2>,
    /// Kerb to kerb, metres.
    pub width: f32,
    /// 0 is a trail, not for cars.
    pub limit_kmh: u8,
    pub walk: bool,
}

/// Land without a town on it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Wild {
    Woods,
    Meadow,
    Ridge,
    FreshWater,
    Beach,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WildPlace {
    pub kind: Wild,
    pub outline: Vec<Vec2>,
    /// Outlines of other land inside it.
    pub holes: Vec<Vec<Vec2>>,
}

/// Everything that stands on the island.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Town {
    pub lots: Vec<Lot>,
    pub junctions: Vec<Vec2>,
    pub roads: Vec<Road>,
    pub wilds: Vec<WildPlace>,
}

/// The shared island's buildings, streets and wild places.
#[must_use]
pub fn town() -> &'static Town {
    static TOWN: OnceLock<Town> = OnceLock::new();
    TOWN.get_or_init(|| serde_json::from_str(include_str!("../data/town.json")).expect("the crate's tests read this file"))
}

/// A street before it is cut at its junctions.
#[derive(Clone, Debug)]
pub struct Street {
    pub name: String,
    pub line: Vec<Vec2>,
    pub width: f32,
    pub limit_kmh: u8,
    pub walk: bool,
}

/// A building before it has an address.
#[derive(Clone, Debug)]
pub struct Site {
    pub district: u8,
    pub what: Use,
    pub model: String,
    pub at: Vec2,
    pub size: Vec2,
    /// `None` when the front is whichever side has the nearest street.
    pub yaw: Option<f32>,
    pub floors: u8,
}

/// Collects streets and buildings, then makes a [`Town`] of them.
#[derive(Clone, Debug, Default)]
pub struct Draft {
    pub streets: Vec<Street>,
    pub sites: Vec<Site>,
}

/// Junctions closer than this are one.
const ONE_PLACE: f32 = 5.0;

fn cross_at(a: [Vec2; 2], b: [Vec2; 2]) -> Option<(f32, f32)> {
    let (r, s) = (a[1] - a[0], b[1] - b[0]);
    let d = r.perp_dot(s);
    if d.abs() < 1e-6 {
        return None;
    }
    let (t, u) = ((b[0] - a[0]).perp_dot(s) / d, (b[0] - a[0]).perp_dot(r) / d);
    ((0.0..=1.0).contains(&t) && (0.0..=1.0).contains(&u)).then_some((t, u))
}

/// Metres along the line to its nearest point, and that point.
fn nearest(line: &[Vec2], p: Vec2) -> (f32, Vec2) {
    let mut best = (0.0, line[0]);
    let mut run = 0.0;
    for w in line.windows(2) {
        let d = w[1] - w[0];
        let t = ((p - w[0]).dot(d) / d.length_squared().max(1e-9)).clamp(0.0, 1.0);
        let q = w[0] + d * t;
        if q.distance_squared(p) < best.1.distance_squared(p) {
            best = (run + d.length() * t, q);
        }
        run += d.length();
    }
    best
}

fn length(line: &[Vec2]) -> f32 {
    line.windows(2).map(|w| w[0].distance(w[1])).sum()
}

/// The point so many metres along a line.
fn point(line: &[Vec2], far: f32) -> Vec2 {
    let mut left = far;
    for w in line.windows(2) {
        let long = w[0].distance(w[1]);
        if left <= long {
            return w[0].lerp(w[1], left / long.max(1e-9));
        }
        left -= long;
    }
    line[line.len() - 1]
}

/// The part of a line between two distances along it.
fn part(line: &[Vec2], a: f32, b: f32) -> Vec<Vec2> {
    let mut out = Vec::new();
    let mut run = 0.0;
    for w in line.windows(2) {
        let long = w[0].distance(w[1]);
        let at = |t: f32| w[0].lerp(w[1], ((t - run) / long.max(1e-9)).clamp(0.0, 1.0));
        if run + long >= a && run <= b {
            if out.is_empty() {
                out.push(at(a));
            }
            out.push(at(b.min(run + long)));
        }
        run += long;
    }
    out.dedup_by(|a, b| a.distance(*b) < 0.05);
    out
}

/// Leaves out points that lie on the line anyway.
fn simple(line: &[Vec2], off: f32) -> Vec<Vec2> {
    let (Some(&a), Some(&b)) = (line.first(), line.last()) else { return Vec::new() };
    let far = |p: Vec2| nearest(&[a, b], p).1.distance(p);
    let worst = (1..line.len().saturating_sub(1)).max_by(|&i, &j| far(line[i]).total_cmp(&far(line[j])));
    match worst {
        Some(i) if far(line[i]) > off => {
            let mut left = simple(&line[..=i], off);
            left.pop();
            left.extend(simple(&line[i..], off));
            left
        }
        _ => vec![a, b],
    }
}

impl Draft {
    /// Cuts the streets at their junctions and gives every building its street and number.
    /// Buildings farther than 150 m from any street that can be walked keep the nearest one.
    #[must_use]
    pub fn finish(mut self) -> Town {
        self.streets.retain(|s| s.line.len() > 1 && length(&s.line) > 1.0);
        for s in &mut self.streets {
            s.line = simple(&s.line, 0.25);
        }
        let (mut t, mut start) = self.cut();
        // where slopes break a street off, a path goes on to the next one
        loop {
            let paths = t.missing_paths();
            if paths.is_empty() {
                break;
            }
            self.streets.extend(paths);
            (t, start) = self.cut();
        }

        let mut used: HashSet<u32> = HashSet::new();
        let mut numbers: BTreeMap<(String, u8), HashSet<u32>> = BTreeMap::new();
        for s in &self.sites {
            let quarter = std::f32::consts::FRAC_PI_2;
            let fronts: Vec<f32> = s.yaw.map_or_else(|| (0..4).map(|k| k as f32 * quarter).collect(), |y| vec![y]);
            let mut best: Option<(f32, f32, usize, f32)> = None;
            for yaw in fronts {
                let ahead = Vec2::new(yaw.sin(), yaw.cos());
                // with a free choice of sides the size is that of the box, X by Z
                let deep = if s.yaw.is_none() && ahead.x.abs() > 0.5 { s.size.x } else { s.size.y };
                let door = s.at + ahead * deep * 0.5;
                for (i, r) in t.roads.iter().enumerate().filter(|(_, r)| r.walk && r.limit_kmh > 0) {
                    let (along, q) = nearest(&r.line, door);
                    let far = q.distance(door);
                    // the street it looks at, not one it stands beside
                    let cost = far * (1.6 - (q - door).normalize_or_zero().dot(ahead));
                    if best.is_none_or(|b| cost < b.0) {
                        best = Some((cost, yaw, i, along));
                    }
                }
            }
            let Some((_, yaw, road, along)) = best else { continue };
            let cell = ((s.at + SIZE_M * 0.5) / 4.0).as_uvec2();
            let mut id = cell.x << 11 | cell.y;
            while !used.insert(id) {
                id += 1 << 22;
            }
            let size = if s.yaw.is_none() && yaw.sin().abs() > 0.5 { Vec2::new(s.size.y, s.size.x) } else { s.size };
            let r = &t.roads[road];
            let run = start[road] + along;
            let left = (r.line[1] - r.line[0]).perp_dot(s.at - r.line[0]) > 0.0;
            let taken = numbers.entry((r.name.clone(), s.district)).or_default();
            let mut number = (run / 4.0) as u32 * 2 + 1 + u32::from(left);
            while !taken.insert(number) {
                number += 2;
            }
            let address = format!("{number} {}, {}", r.name, DISTRICTS[s.district as usize].name);
            t.lots.push(Lot { id, address, district: s.district, what: s.what, model: s.model.clone(), at: s.at, size, yaw, floors: s.floors, road: road as u32, along });
        }
        t.settle_uses();
        t.round();
        t
    }

    /// Roads and junctions, and where each road starts along its whole street.
    fn cut(&mut self) -> (Town, Vec<f32>) {
        // an end that lies on or beside another road runs on to its middle
        let mut cuts: Vec<Vec<f32>> = self.streets.iter().map(|s| vec![0.0, length(&s.line)]).collect();
        for i in 0..self.streets.len() {
            for last in [false, true] {
                let s = &self.streets[i];
                let p = if last { s.line[s.line.len() - 1] } else { s.line[0] };
                let near = (0..self.streets.len())
                    .filter(|&k| k != i)
                    .map(|k| (nearest(&self.streets[k].line, p).1, self.streets[k].width))
                    .filter(|(q, wide)| q.distance(p) < wide * 0.5 + 6.0)
                    .min_by(|a, b| a.0.distance(p).total_cmp(&b.0.distance(p)));
                let Some((q, _)) = near else { continue };
                if q.distance(p) > 0.05 {
                    let line = &mut self.streets[i].line;
                    if last { line.push(q) } else { line.insert(0, q) }
                }
            }
        }
        for (c, s) in cuts.iter_mut().zip(&self.streets) {
            c[1] = length(&s.line);
        }
        for i in 0..self.streets.len() {
            for k in 0..self.streets.len() {
                if i == k {
                    continue;
                }
                let (a, b) = (&self.streets[i].line, &self.streets[k].line);
                for p in [b[0], b[b.len() - 1]] {
                    let (t, q) = nearest(a, p);
                    if q.distance(p) < 0.5 {
                        cuts[i].push(t);
                    }
                }
                if k > i {
                    let (mut ra, mut found) = (0.0, Vec::new());
                    for u in a.windows(2) {
                        let mut rb = 0.0;
                        for v in b.windows(2) {
                            if let Some((t, s)) = cross_at([u[0], u[1]], [v[0], v[1]]) {
                                found.push((ra + t * u[0].distance(u[1]), rb + s * v[0].distance(v[1])));
                            }
                            rb += v[0].distance(v[1]);
                        }
                        ra += u[0].distance(u[1]);
                    }
                    for (x, y) in found {
                        cuts[i].push(x);
                        cuts[k].push(y);
                    }
                }
            }
        }

        let mut t = Town::default();
        let mut places: HashMap<IVec2, Vec<u32>> = HashMap::new();
        let mut junction = |p: Vec2, all: &mut Vec<Vec2>| {
            let c = (p / ONE_PLACE).floor().as_ivec2();
            let near = (-1..=1).flat_map(|x| (-1..=1).map(move |y| c + IVec2::new(x, y))).filter_map(|c| places.get(&c)).flatten().copied().find(|&j| all[j as usize].distance(p) < ONE_PLACE);
            near.unwrap_or_else(|| {
                all.push(p);
                places.entry(c).or_default().push(all.len() as u32 - 1);
                all.len() as u32 - 1
            })
        };
        // where each piece starts along its whole street, for the house numbers
        let mut start = Vec::new();
        for (s, mut c) in self.streets.iter().zip(cuts) {
            c.sort_by(f32::total_cmp);
            let end = c.last().copied().unwrap_or_default();
            c.dedup_by(|a, b| *a - *b < ONE_PLACE);
            if let Some(l) = c.last_mut() && end - *l < ONE_PLACE {
                *l = end;
            }
            for w in c.windows(2) {
                let mut line = part(&s.line, w[0], w[1]);
                if line.len() < 2 {
                    continue;
                }
                let ends = [junction(line[0], &mut t.junctions), junction(line[line.len() - 1], &mut t.junctions)];
                if ends[0] == ends[1] {
                    continue;
                }
                line[0] = t.junctions[ends[0] as usize];
                let n = line.len() - 1;
                line[n] = t.junctions[ends[1] as usize];
                t.roads.push(Road { name: s.name.clone(), ends, line, width: s.width, limit_kmh: s.limit_kmh, walk: s.walk });
                start.push(w[0]);
            }
        }
        (t, start)
    }
}


impl Town {
    /// Every town has a police station, a clinic, a college and enough groceries, if nobody placed any.
    fn settle_uses(&mut self) {
        for (d, district) in DISTRICTS.iter().enumerate() {
            let mut near: Vec<usize> = (0..self.lots.len()).filter(|&i| usize::from(self.lots[i].district) == d).collect();
            if near.len() < 80 {
                continue;
            }
            near.sort_by(|&a, &b| self.lots[a].at.distance(district.middle()).total_cmp(&self.lots[b].at.distance(district.middle())));
            let common = |w: Use| matches!(w, Use::House | Use::Flats | Use::Shop | Use::Office);
            let mut place = |what: Use, want: usize| {
                let have = near.iter().filter(|&&i| self.lots[i].what == what).count();
                for k in have..want {
                    // spread over the town, the first one near its middle
                    let from = near.len() * k / want + 5 * what as usize;
                    if let Some(&i) = near.iter().cycle().skip(from).take(near.len()).find(|&&i| common(self.lots[i].what)) {
                        self.lots[i].what = what;
                    }
                }
            };
            place(Use::Police, 1);
            place(Use::Clinic, near.len().div_ceil(600));
            place(Use::College, 1);
            place(Use::Grocery, near.len().div_ceil(150));
        }
    }

    /// Centimetres are fine enough, and make a small file.
    fn round(&mut self) {
        let r = |x: &mut f32| *x = (*x * 100.0).round() / 100.0;
        let v = |p: &mut Vec2| *p = (*p * 100.0).round() / 100.0;
        for l in &mut self.lots {
            v(&mut l.at);
            v(&mut l.size);
            l.yaw = (l.yaw.rem_euclid(std::f32::consts::TAU) * 1000.0).round() / 1000.0;
            r(&mut l.along);
        }
        self.junctions.iter_mut().for_each(v);
        self.roads.iter_mut().flat_map(|r| &mut r.line).for_each(v);
    }

    /// For every cut-off part of the network, the shortest way to a road that is not in it.
    fn missing_paths(&self) -> Vec<Street> {
        let part = self.parts();
        let of = |r: &Road| part[r.ends[0] as usize];
        let mut sizes: BTreeMap<usize, usize> = BTreeMap::new();
        self.roads.iter().for_each(|r| *sizes.entry(of(r)).or_default() += 1);
        let Some((&main, _)) = sizes.iter().max_by_key(|(_, n)| **n) else { return Vec::new() };
        let mut done: HashSet<[usize; 2]> = HashSet::new();
        let mut out = Vec::new();
        for &own in sizes.keys().filter(|&&k| k != main) {
            let steps = self.roads.iter().filter(|r| of(r) == own).flat_map(|r| {
                let long = length(&r.line);
                let n = (long / 5.0).ceil() as u32;
                (0..=n).map(move |i| point(&r.line, long * i as f32 / n as f32))
            });
            let best = steps
                .flat_map(|p| self.roads.iter().filter(|r| of(r) != own).map(move |r| (p, nearest(&r.line, p).1, of(r))))
                .min_by(|a, b| a.0.distance(a.1).total_cmp(&b.0.distance(b.1)));
            if let Some((p, q, other)) = best && done.insert([own.min(other), own.max(other)]) {
                // a rough lane where it is short, else only a path
                let (width, limit_kmh) = if p.distance(q) < 45.0 { (3.0, 10) } else { (2.0, 0) };
                out.push(Street { name: "Senda".to_owned(), line: vec![p, q], width, limit_kmh, walk: true });
            }
        }
        out
    }

    /// Junctions that can be reached from the first one of the largest connected part.
    #[must_use]
    pub fn connected(&self) -> Vec<bool> {
        let part = self.parts();
        let mut sizes = vec![0; part.iter().max().map_or(0, |m| m + 1)];
        part.iter().for_each(|&p| sizes[p] += 1);
        let largest = (0..sizes.len()).max_by_key(|&i| sizes[i]);
        part.iter().map(|p| Some(*p) == largest).collect()
    }

    /// The connected part each junction is in.
    fn parts(&self) -> Vec<usize> {
        let mut next: Vec<Vec<u32>> = vec![Vec::new(); self.junctions.len()];
        for r in &self.roads {
            next[r.ends[0] as usize].push(r.ends[1]);
            next[r.ends[1] as usize].push(r.ends[0]);
        }
        let mut part = vec![usize::MAX; next.len()];
        let mut count = 0;
        for i in 0..next.len() {
            if part[i] != usize::MAX {
                continue;
            }
            let mut open = vec![i as u32];
            part[i] = count;
            while let Some(j) = open.pop() {
                for &k in &next[j as usize] {
                    if part[k as usize] == usize::MAX {
                        part[k as usize] = count;
                        open.push(k);
                    }
                }
            }
            count += 1;
        }
        part
    }
}

/// Side of the squares wild land is told apart in.
const PLOT: f32 = 64.0;

/// The wild land of the island as outlines on a grid of 64 m. `built` says how far inside a town
/// a place is, metres.
#[must_use]
pub fn wilds(isla: &Isla, built: impl Fn(Vec2) -> f32) -> Vec<WildPlace> {
    let f = isla.map.height_field();
    let n = (SIZE_M / PLOT) as i32;
    let kind = |c: IVec2| -> Option<Wild> {
        if c.min_element() < 0 || c.max_element() >= n {
            return None;
        }
        // the commonest of nine points
        let mut votes: BTreeMap<Option<Wild>, u32> = BTreeMap::new();
        for k in 0..9 {
            let p = (c.as_vec2() + (Vec2::new((k % 3) as f32, (k / 3) as f32) + 0.5) / 3.0) * PLOT - SIZE_M * 0.5;
            let h = f.sample_bilinear(p);
            let g = f.world_to_grid(p).round().max(Vec2::ZERO).as_uvec2();
            let trees = isla.map.ground.trees.get_f32(g.x, g.y);
            let slope = f.slope_at(p).tan();
            let what = if h < 0.0 || built(p) > 0.0 {
                if h < 0.0 && isla.shape.inland(p) > 220.0 { Some(Wild::FreshWater) } else { None }
            } else if isla.map.land.land.channel.get_f32(g.x, g.y) > 0.5 {
                Some(Wild::FreshWater)
            } else if h < 7.0 {
                Some(Wild::Beach)
            } else if h > 520.0 || slope > 0.85 {
                Some(Wild::Ridge)
            } else {
                // as thick as the forest that is drawn
                let wet = 0.42 + 0.35 * smooth(1500.0, -2500.0, p.x);
                Some(if (trees * 0.9 + wet * 0.6) * smooth(1.1, 0.6, slope) > 0.42 { Wild::Woods } else { Wild::Meadow })
            };
            *votes.entry(what).or_default() += if what == Some(Wild::FreshWater) { 3 } else { 1 };
        }
        votes.into_iter().max_by_key(|v| v.1).and_then(|v| v.0)
    };
    let all: HashMap<IVec2, Wild> = (0..n * n).map(|i| IVec2::new(i % n, i / n)).filter_map(|c| Some((c, kind(c)?))).collect();
    outlines(&all, n)
}

const SIDES: [IVec2; 4] = [IVec2::new(0, -1), IVec2::new(1, 0), IVec2::new(0, 1), IVec2::new(-1, 0)];

fn outlines(all: &HashMap<IVec2, Wild>, n: i32) -> Vec<WildPlace> {
    let mut seen: HashSet<IVec2> = HashSet::new();
    let mut out = Vec::new();
    for c in (0..n * n).map(|i| IVec2::new(i % n, i / n)) {
        let Some(&kind) = all.get(&c) else { continue };
        if !seen.insert(c) {
            continue;
        }
        let (mut open, mut cells) = (vec![c], HashSet::from([c]));
        while let Some(c) = open.pop() {
            for q in SIDES.map(|s| c + s) {
                if all.get(&q) == Some(&kind) && seen.insert(q) {
                    cells.insert(q);
                    open.push(q);
                }
            }
        }
        if cells.len() < 3 && kind != Wild::FreshWater {
            continue;
        }
        // the edges of the squares, each with the land on its right, joined to rings
        let corner = [IVec2::ZERO, IVec2::X, IVec2::ONE, IVec2::Y];
        let mut edges: BTreeMap<[i32; 2], Vec<IVec2>> = BTreeMap::new();
        for &c in &cells {
            for (k, s) in SIDES.iter().enumerate() {
                if !cells.contains(&(c + *s)) {
                    edges.entry((c + corner[k]).to_array()).or_default().push(c + corner[(k + 1) % 4]);
                }
            }
        }
        for e in edges.values_mut() {
            e.sort_by_key(|p| p.to_array());
        }
        let mut rings: Vec<Vec<Vec2>> = Vec::new();
        while let Some(first) = edges.iter().find(|e| !e.1.is_empty()).map(|e| *e.0) {
            let mut ring: Vec<IVec2> = vec![IVec2::from(first)];
            loop {
                let here = ring[ring.len() - 1];
                let from = ring.len().checked_sub(2).map(|i| here - ring[i]);
                let ways = edges.get_mut(&here.to_array()).expect("rings close");
                // where two squares touch at a corner, turn right and stay on this one
                let i = from.and_then(|d| ways.iter().position(|w| d.perp_dot(*w - here) > 0)).unwrap_or(0);
                let next = ways.remove(i);
                if next.to_array() == first {
                    break;
                }
                ring.push(next);
            }
            let m = ring.len();
            let kept = (0..m).filter(|&i| (ring[i] - ring[(i + m - 1) % m]).perp_dot(ring[(i + 1) % m] - ring[i]) != 0);
            rings.push(kept.map(|i| ring[i].as_vec2() * PLOT - SIZE_M * 0.5).collect());
        }
        let area = |r: &Vec<Vec2>| (0..r.len()).map(|i| r[i].perp_dot(r[(i + 1) % r.len()])).sum::<f32>().abs();
        rings.sort_by(|a, b| area(b).total_cmp(&area(a)));
        let outline = rings.remove(0);
        out.push(WildPlace { kind, outline, holes: rings });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn street(name: &str, line: &[[f32; 2]]) -> Street {
        Street { name: name.into(), line: line.iter().map(|p| Vec2::from(*p)).collect(), width: 10.0, limit_kmh: 40, walk: true }
    }

    #[test]
    fn streets_are_cut_where_they_meet() {
        let mut d = Draft::default();
        d.streets.push(street("A", &[[0.0, 0.0], [100.0, 0.0]]));
        d.streets.push(street("B", &[[50.0, -40.0], [50.0, 40.0]]));
        // ends at the kerb of B and runs on to its middle
        d.streets.push(street("C", &[[200.0, 30.0], [56.0, 30.0]]));
        d.sites.push(Site { district: 0, what: Use::House, model: "test".into(), at: Vec2::new(25.0, 12.0), size: Vec2::new(8.0, 10.0), yaw: None, floors: 2 });
        let t = d.finish();
        assert_eq!(t.roads.len(), 2 + 3 + 1);
        assert!(t.connected().iter().all(|c| *c));
        let l = &t.lots[0];
        assert_eq!(t.roads[l.road as usize].name, "A");
        assert!((l.along - 25.0).abs() < 0.1 && l.ahead().y < -0.99, "{l:?}");
        assert_eq!(l.address, "14 A, Midtown");
    }

    #[test]
    fn a_ring_of_land_has_a_hole() {
        let all = (0..9).map(|i| IVec2::new(i % 3, i / 3)).filter(|c| *c != IVec2::ONE).map(|c| (c, Wild::Woods)).collect();
        let w = outlines(&all, 3);
        assert_eq!((w.len(), w[0].outline.len(), w[0].holes.len(), w[0].holes[0].len()), (1, 4, 1, 4));
    }

    #[test]
    fn the_shared_town_is_sound() {
        let t = town();
        assert!(t.lots.len() > 3000 && t.roads.len() > 500, "{} lots, {} roads", t.lots.len(), t.roads.len());
        let ids: HashSet<_> = t.lots.iter().map(|l| l.id).collect();
        let addresses: HashSet<_> = t.lots.iter().map(|l| &l.address).collect();
        assert_eq!((ids.len(), addresses.len()), (t.lots.len(), t.lots.len()));
        for r in &t.roads {
            for (p, j) in [(r.line[0], r.ends[0]), (r.line[r.line.len() - 1], r.ends[1])] {
                assert!(p.distance(t.junctions[j as usize]) < 0.02, "{}", r.name);
            }
        }
        let on = t.connected();
        for (d, district) in DISTRICTS.iter().enumerate() {
            let own: Vec<_> = t.lots.iter().filter(|l| usize::from(l.district) == d).collect();
            assert!(own.len() > 20, "{} has {} buildings", district.name, own.len());
            for l in &own {
                assert!(district.contains(l.at), "{} is outside", l.address);
                assert!(l.floors > 0 && l.size.min_element() > 2.0, "{l:?}");
            }
            // one can drive there from everywhere
            let joined = own.iter().filter(|l| on[t.roads[l.road as usize].ends[0] as usize]).count();
            assert!(joined * 10 > own.len() * 9, "{}: {joined} of {} on the network", district.name, own.len());
        }
        for k in [Wild::Woods, Wild::Meadow, Wild::Ridge, Wild::FreshWater, Wild::Beach] {
            assert!(t.wilds.iter().any(|w| w.kind == k), "no {k:?}");
        }
    }
}
