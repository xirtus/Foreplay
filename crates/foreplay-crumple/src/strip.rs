// SPDX-License-Identifier: MPL-2.0
//! Taking a car apart piece by piece, the way a mechanic does, and putting it back.
//!
//! Every car in the garage gets this from what it already says about itself: its parts, their
//! welds and bolts, and where they are. `Strip::of(&car)` works out for each part what holds it,
//! what has to come off first, what only has to be opened, and which way it comes out. `Job`
//! keeps track of one car on the stands. Names that need a rule of their own go in `rules.rs`.

mod rules;

use crate::kit::{Car, Finish, Piece};
use crate::rig::{Fix, Role};
use bevy_math::{IVec3, Vec3};
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};

/// What holds two parts together.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Hold {
    /// Thread size in millimetres.
    Bolt(u8),
    Screw,
    /// Push-in clip of plastic or spring steel.
    Clip,
    /// A lock that lets go when the lid or door is opened.
    Latch,
    /// Drilled out.
    SpotWeld,
    /// The edge of a skin folded over its frame.
    Hem,
    /// Cut with a wire.
    Glue,
    /// A tyre on its rim.
    Bead,
    /// Heads chiselled off and driven out.
    Rivet,
    /// An iron tyre shrunk onto its wheel: it lets go when it is hot.
    Shrunk,
    /// Wheels and pins forced into place.
    Press,
}

impl Hold {
    /// What it takes to undo it.
    #[must_use]
    pub fn tool(self) -> String {
        match self {
            Self::Bolt(m) => format!("{} mm socket", match m { 0..=5 => 8, 6 => 10, 7..=8 => 12, 9..=10 => 14, 11..=12 => 17, 13..=14 => 19, 15..=18 => 24, 19..=22 => 32, 23..=27 => 36, _ => 46 }),
            Self::Screw => "screwdriver".into(),
            Self::Clip => "trim lever".into(),
            Self::Latch => "by hand".into(),
            Self::SpotWeld => "spot weld drill".into(),
            Self::Hem => "grinder and chisel".into(),
            Self::Glue => "cutting wire".into(),
            Self::Bead => "tyre machine".into(),
            Self::Rivet => "chisel and punch".into(),
            Self::Shrunk => "ring of gas flames".into(),
            Self::Press => "wheel press".into(),
        }
    }

    const fn fast(self) -> bool {
        matches!(self, Self::SpotWeld | Self::Hem | Self::Bead | Self::Press)
    }
}

/// One bolt, clip or weld.
#[derive(Clone, Copy, Debug)]
pub struct Fastener {
    pub hold: Hold,
    pub at: Vec3,
    /// The two parts it joins.
    pub a: u32,
    pub b: u32,
}

/// One line of the parts book. Parts are numbered as the car makes them.
#[derive(Clone, Debug)]
pub struct Card {
    /// The name the car gives it.
    pub name: String,
    /// The same as a parts book has it: "COVER, FRONT BUMPER".
    pub label: String,
    /// Our own part number; left and right differ in the last letter.
    pub number: String,
    pub page: u8,
    pub kg: f32,
    pub middle: Vec3,
    /// Its fasteners, by number in `Strip::fasteners`.
    pub held: Vec<u32>,
    /// What has to be off the car first.
    pub needs: Vec<u32>,
    /// What only has to be open.
    pub opens: Vec<u32>,
    /// What it is welded or folded onto: that comes off the car first and the two part on the bench.
    pub bench: Option<u32>,
    /// Which way it comes out.
    pub out: Vec3,
    /// How much of that way is free of parts that are still there, 0 to 1.
    pub clear: f32,
}

/// How one car comes apart.
#[derive(Clone, Debug)]
pub struct Strip {
    pub cards: Vec<Card>,
    pub fasteners: Vec<Fastener>,
    /// Every part once, the first off first.
    pub order: Vec<u32>,
    turn: Vec<u32>,
    near: Vec<Vec<u32>>,
}

/// Edge of the boxes that parts are sampled into.
const BOX: f32 = 0.02;
/// How far a part has to move to be out.
const LEG: i32 = 22;

fn boxes(p: &Piece) -> Vec<IVec3> {
    let mut out = HashSet::new();
    for t in &p.mesh.tris {
        let c = t.map(|i| p.mesh.points[i as usize]);
        let long = c[0].distance(c[1]).max(c[1].distance(c[2])).max(c[2].distance(c[0]));
        let n = (long / (0.7 * BOX)).ceil().clamp(1.0, 400.0) as u32;
        for i in 0..=n {
            for j in 0..=n - i {
                let (u, v) = (i as f32 / n as f32, j as f32 / n as f32);
                out.insert(((c[0] + (c[1] - c[0]) * u + (c[2] - c[0]) * v) / BOX).floor().as_ivec3());
            }
        }
    }
    let mut out: Vec<_> = out.into_iter().collect();
    out.sort_unstable_by_key(|b| b.to_array());
    out
}

fn centre(b: IVec3) -> Vec3 {
    (b.as_vec3() + 0.5) * BOX
}

/// Where two parts meet: boxes of `a` close to one of `b`.
fn meet(a: &[IVec3], b: &HashSet<IVec3>, reach: f32) -> Vec<Vec3> {
    let r = (reach / BOX).ceil() as i32;
    // most of a large part is nowhere near: leave that out first
    let block = |p: &IVec3| *p >> 4;
    let blocks: HashSet<IVec3> = b.iter().map(block).collect();
    let a: Vec<IVec3> = a.iter().copied().filter(|p| r > 16 || (-1..=1).any(|x| (-1..=1).any(|y| (-1..=1).any(|z| blocks.contains(&(block(p) + IVec3::new(x, y, z))))))).collect();
    if a.is_empty() {
        return vec![];
    }
    for r in 0..=r.max(12) {
        let hits: Vec<Vec3> = a
            .iter()
            .filter(|p| (-r..=r).any(|x| (-r..=r).any(|y| (-r..=r).any(|z| x.abs().max(y.abs()).max(z.abs()) == r && b.contains(&(**p + IVec3::new(x, y, z)))))))
            .map(|p| centre(*p))
            .collect();
        if !hits.is_empty() {
            return hits;
        }
    }
    vec![]
}

/// Up to `most` of these places, spread out and at least `apart` from each other.
fn spread(places: &[Vec3], most: usize, apart: f32) -> Vec<Vec3> {
    let Some(&first) = places.iter().min_by(|a, b| (a.x + a.y + a.z).total_cmp(&(b.x + b.y + b.z))) else { return vec![] };
    let mut out = vec![first];
    let mut far: Vec<f32> = places.iter().map(|p| p.distance(first)).collect();
    while out.len() < most {
        let k = (0..places.len()).max_by(|&a, &b| far[a].total_cmp(&far[b])).unwrap_or(0);
        if far[k] < apart {
            break;
        }
        out.push(places[k]);
        far.iter_mut().zip(places).for_each(|(f, p)| *f = f.min(p.distance(places[k])));
    }
    out
}

fn side(name: &str) -> i8 {
    i8::from(name.split(' ').any(|w| w == "left")) - i8::from(name.split(' ').any(|w| w == "right"))
}

const fn bolt(newtons: f32) -> Hold {
    Hold::Bolt(match newtons as u32 {
        0..=3_000 => 5,
        3_001..=6_500 => 6,
        6_501..=12_500 => 8,
        12_501..=22_500 => 10,
        22_501..=36_000 => 12,
        36_001..=70_000 => 14,
        _ => 18,
    })
}

/// What each part of a solid lump sits on, or a part that rides on another.
fn hosts(parts: &[Piece]) -> Vec<Option<u32>> {
    let index: HashMap<&str, u32> = parts.iter().enumerate().map(|(i, p)| (p.name.as_str(), i as u32)).collect();
    let mut lumps: HashMap<&str, Vec<usize>> = HashMap::new();
    for (i, p) in parts.iter().enumerate() {
        if let Role::Lump(l, _) = &p.role {
            lumps.entry(l).or_default().push(i);
        }
    }
    // everything in a lump sits on its heaviest part, wheels aside
    let weight = |i: usize| parts[i].mass - if [" tyre ", " wheel "].iter().any(|w| rules::plain(&parts[i].name).ends_with(w)) { 1000.0 } else { 0.0 };
    let heavy: HashMap<&str, usize> = lumps.iter().map(|(l, m)| (*l, *m.iter().max_by(|a, b| weight(**a).total_cmp(&weight(**b))).expect("a lump has parts"))).collect();
    let sits = |i: usize, l: &str| {
        let name = rules::plain(&parts[i].name);
        let ends = |n: &str, w: &str| rules::plain(n).ends_with(&format!(" {w} "));
        let (_, on) = rules::SITS.iter().find(|r| r.0.iter().any(|w| name.ends_with(&format!(" {w} "))))?;
        on.iter().find_map(|w| {
            lumps[l]
                .iter()
                .filter(|&&k| k != i && ends(&parts[k].name, w) && side(&parts[k].name) * side(&parts[i].name) >= 0)
                // front with front, inner with inner
                .max_by_key(|&&k| (parts[k].name.split(' ').filter(|w| parts[i].name.split(' ').any(|v| v == *w)).count(), std::cmp::Reverse(k)))
                .copied()
        })
    };
    let mut out: Vec<Option<u32>> = (0..parts.len())
        .map(|i| match &parts[i].role {
            Role::Rides(on) => index.get(on.as_str()).copied(),
            Role::Lump(l, _) => {
                let root = heavy[l.as_str()];
                if i == root { None } else { Some(sits(i, l).unwrap_or(root) as u32) }
            }
            Role::Sheet(_) => None,
        })
        .collect();
    // no circles
    for i in 0..out.len() {
        let (mut k, mut n) = (i, 0);
        while let Some(h) = out[k] {
            k = h as usize;
            n += 1;
            if n > 40 {
                out[i] = match &parts[i].role {
                    Role::Lump(l, _) => Some(heavy[l.as_str()] as u32).filter(|h| *h as usize != i),
                    _ => None,
                };
                break;
            }
        }
    }
    out
}

/// Everything that holds the car together, one by one.
fn fasten(car: &str, parts: &[Piece], fixes: &[Fix], host: &[Option<u32>], grid: &[Vec<IVec3>], turn: &[f32]) -> Vec<Fastener> {
    let index: HashMap<&str, usize> = parts.iter().enumerate().map(|(i, p)| (p.name.as_str(), i)).collect();
    let sets: Vec<HashSet<IVec3>> = grid.par_iter().map(|g| g.iter().copied().collect()).collect();
    let glass = |i: usize| matches!(&parts[i].role, Role::Sheet(m) if (2300.0..2650.0).contains(&m.density) && turn[i] < 7.0);
    let plastic = |i: usize| matches!(&parts[i].role, Role::Sheet(m) if m.density < 2000.0);
    let shell = |i: usize| turn[i] >= 15.0;
    let hinged = |i: usize| rules::opens(&parts[i].name);
    // the strongest pins of a door are its hinges
    let mut hinge: HashMap<usize, f32> = HashMap::new();
    for f in fixes {
        if let Fix::Pin { a, b, strength, .. } = f {
            for k in [index[a.as_str()], index[b.as_str()]] {
                let s = hinge.entry(k).or_insert(0.0);
                *s = s.max(*strength);
            }
        }
    }
    let mut out: Vec<Fastener> = fixes
        .par_iter()
        .flat_map_iter(|f| match f {
            Fix::Pin { a, b, at, strength, .. } => {
                let (a, b) = (index[a.as_str()], index[b.as_str()]);
                let latch = [a, b].iter().any(|&k| hinged(k) && *strength < 0.95 * hinge[&k]);
                vec![Fastener { hold: if latch { Hold::Latch } else { bolt(*strength) }, at: *at, a: a as u32, b: b as u32 }]
            }
            Fix::Seam { a, b, reach, pitch, strength } => {
                let (a, b) = (index[a.as_str()], index[b.as_str()]);
                let (small, big) = if grid[a].len() <= grid[b].len() { (a, b) } else { (b, a) };
                let door = |i: usize| rules::plain(&parts[i].name).contains(" door ") || turn[i] < 5.0;
                let skin = |i: usize, j: usize| hinged(i) && rules::plain(&parts[j].name).trim_end().ends_with("frame") && !rules::plain(&parts[j].name).contains(" window ");
                let (hold, pitch) = if glass(a) || glass(b) {
                    if door(a) || door(b) { (Hold::Clip, 0.25) } else { (Hold::Glue, 0.05) }
                } else if skin(a, b) || skin(b, a) {
                    (Hold::Hem, *pitch)
                } else if plastic(a) || plastic(b) {
                    (Hold::Clip, pitch.max(0.1))
                } else if (shell(a) && shell(b)) || *pitch < 0.095 {
                    (Hold::SpotWeld, *pitch)
                } else if parts[small].name.contains("casing") {
                    (Hold::Clip, *pitch)
                } else {
                    (bolt(strength.min(6_000.0)), *pitch)
                };
                spread(&meet(&grid[small], &sets[big], *reach), 90, pitch).into_iter().map(|at| Fastener { hold, at, a: a as u32, b: b as u32 }).collect()
            }
        })
        .collect();
    let small: Vec<Fastener> = (0..parts.len())
        .into_par_iter()
        .flat_map_iter(|i| {
            let Some(h) = host[i] else { return vec![] };
            let (p, on) = (&parts[i], &parts[h as usize]);
            let name = rules::plain(&p.name);
            let lump = matches!(p.role, Role::Lump(..));
            let (hold, most) = if let Some((hold, most)) = rules::hold(car, &p.name) {
                (hold, most)
            } else if name.contains(" tyre ") && !lump_word(&on.name, "tyre") {
                (Hold::Bead, 2)
            } else if ["belts", "belt", "fan belt", "letters", "whitewall"].iter().any(|w| name.ends_with(&format!(" {w} "))) || name.contains(" nuts ") {
                // slips off, or is the fastener itself
                return vec![];
            } else if lump && matches!(p.finish, Finish::Tyre) {
                (Hold::Bead, 2)
            } else if lump || p.mass > 2.5 {
                let m = if p.mass > 60.0 { 12 } else if p.mass > 15.0 { 10 } else if p.mass > 1.5 { 8 } else { 6 };
                (Hold::Bolt(m), (2.0 + p.mass / 4.0).min(12.0) as usize)
            } else if matches!(p.finish, Finish::Chrome | Finish::Rubber | Finish::Carpet) || p.mass < 0.25 {
                (Hold::Clip, 6)
            } else {
                (Hold::Screw, 4)
            };
            spread(&meet(&grid[i], &sets[h as usize], 0.02), most, 0.03).into_iter().map(|at| Fastener { hold, at, a: i as u32, b: h }).collect()
        })
        .collect();
    out.extend(small);
    out
}

fn lump_word(name: &str, w: &str) -> bool {
    rules::plain(name).ends_with(&format!(" {w} "))
}

impl Strip {
    #[must_use]
    pub fn of(car: &Car) -> Self {
        let (parts, fixes) = (car.make)();
        Self::new(car.name, &parts, &fixes)
    }

    /// # Panics
    /// When a weld or bolt names a part that is not there.
    #[must_use]
    pub fn new(car: &str, parts: &[Piece], fixes: &[Fix]) -> Self {
        let n = parts.len();
        let grid: Vec<Vec<IVec3>> = parts.par_iter().map(boxes).collect();
        let host = hosts(parts);
        // page and turn
        let known: Vec<Option<(u8, f32)>> = parts.iter().map(|p| rules::look(car, &p.name)).collect();
        let book: Vec<(u8, f32)> = (0..n)
            .map(|i| {
                known[i].unwrap_or_else(|| match (&parts[i].role, host[i].and_then(|h| known[h as usize])) {
                    (Role::Rides(_), Some((page, t))) => (page, if t > 5.8 { 5.3 } else { t - 0.1 }),
                    (Role::Lump(..), Some((page, t))) => (page, t - 0.05),
                    (Role::Sheet(_), _) if parts[i].stage <= 3 => (61, 16.0),
                    _ => (90, 5.3),
                })
            })
            .collect();
        let first: Vec<f32> = book.iter().map(|b| b.1).collect();
        let fasteners = fasten(car, parts, fixes, &host, &grid, &first);
        let mut held = vec![vec![]; n];
        let mut near: Vec<Vec<u32>> = vec![vec![]; n];
        for (k, f) in fasteners.iter().enumerate() {
            held[f.a as usize].push(k as u32);
            held[f.b as usize].push(k as u32);
            near[f.a as usize].push(f.b);
            near[f.b as usize].push(f.a);
        }
        for (i, h) in host.iter().enumerate() {
            if let Some(h) = h {
                near[i].push(*h);
                near[*h as usize].push(i as u32);
            }
        }
        for l in &mut near {
            l.sort_unstable();
            l.dedup();
        }
        // welded or folded onto one thing that itself unbolts
        let fast = |i: usize, j: usize| held[i].iter().map(|&k| &fasteners[k as usize]).any(|f| f.hold.fast() && (f.a as usize == j || f.b as usize == j));
        let loose = |i: usize| first[i] < 15.0 && held[i].iter().any(|&k| !fasteners[k as usize].hold.fast());
        let bolted = |i: usize| held[i].iter().any(|&k| matches!(fasteners[k as usize].hold, Hold::Bolt(_)));
        let bench: Vec<Option<u32>> = (0..n)
            .map(|i| {
                let mut on = near[i].iter().copied().filter(|&j| fast(i, j as usize));
                let h = on.next()?;
                let only = on.next().is_none() && !bolted(i) || matches!(parts[i].finish, Finish::Tyre);
                (only && first[i] < 15.0 && loose(h as usize) && bolted(h as usize)).then_some(h)
            })
            .collect();
        let bench: Vec<Option<u32>> = bench.iter().map(|b| b.filter(|h| bench[*h as usize].is_none())).collect();
        // the order: small things leave before what they sit on, bench work follows what it is on
        let mut sorted: Vec<usize> = (0..n).collect();
        sorted.sort_by(|&a, &b| {
            let key = |i: usize| (first[i], 255 - parts[i].stage, book[i].0, -side(&parts[i].name), parts[i].mass);
            let (x, y) = (key(a), key(b));
            x.0.total_cmp(&y.0).then(x.1.cmp(&y.1)).then(x.2.cmp(&y.2)).then(x.3.cmp(&y.3)).then(x.4.total_cmp(&y.4)).then(a.cmp(&b))
        });
        let mut kids: Vec<Vec<usize>> = vec![vec![]; n];
        let mut later: Vec<Vec<usize>> = vec![vec![]; n];
        for &i in &sorted {
            if let Some(h) = bench[i] {
                later[h as usize].push(i);
            } else if let Some(h) = host[i] {
                kids[h as usize].push(i);
            }
        }
        let mut order = vec![];
        let mut done = vec![false; n];
        fn emit(i: usize, kids: &[Vec<usize>], later: &[Vec<usize>], done: &mut [bool], order: &mut Vec<u32>) {
            if std::mem::replace(&mut done[i], true) {
                return;
            }
            for &k in &kids[i] {
                emit(k, kids, later, done, order);
            }
            order.push(i as u32);
            for &k in &later[i] {
                emit(k, kids, later, done, order);
            }
        }
        for &i in sorted.iter().filter(|&&i| bench[i].is_none()) {
            emit(i, &kids, &later, &mut done, &mut order);
        }
        for &i in &sorted {
            emit(i, &kids, &later, &mut done, &mut order);
        }
        let mut turn = vec![0u32; n];
        order.iter().enumerate().for_each(|(t, &i)| turn[i as usize] = t as u32);

        let mut serial: HashMap<(u8, String), u32> = HashMap::new();
        let mut last: HashMap<u8, u32> = HashMap::new();
        let mut cards: Vec<Card> = (0..n)
            .map(|i| {
                let p = &parts[i];
                let page = book[i].0;
                let both: String = p.name.split(' ').filter(|w| !matches!(*w, "left" | "right")).collect::<Vec<_>>().join(" ");
                let no = *serial.entry((page, both)).or_insert_with(|| {
                    let l = last.entry(page).or_insert(0);
                    *l += 1;
                    *l
                });
                let hand = match side(&p.name) { 1 => "L", -1 => "R", _ => "" };
                let middle = grid[i].iter().map(|b| centre(*b)).sum::<Vec3>() / grid[i].len().max(1) as f32;
                Card {
                    name: p.name.clone(),
                    label: rules::label(&p.name),
                    number: format!("{}-{page}{no:03}{hand}", car[..2].to_uppercase()),
                    page,
                    kg: p.mass,
                    middle,
                    held: std::mem::take(&mut held[i]),
                    needs: vec![],
                    opens: vec![],
                    bench: bench[i],
                    out: Vec3::Y,
                    clear: 1.0,
                }
            })
            .collect();
        // which boxes each part fills
        let mut full: HashMap<IVec3, Vec<u32>> = HashMap::new();
        for (i, g) in grid.iter().enumerate() {
            g.iter().for_each(|b| full.entry(*b).or_default().push(i as u32));
        }
        let mut s = Self { cards: vec![], fasteners, order, turn, near };
        let found: Vec<(Vec<u32>, Vec<u32>, Vec3, f32)> = {
            let hinged: Vec<usize> = (0..n).filter(|&k| rules::opens(&parts[k].name) && bench[k].is_none()).collect();
            (0..n).into_par_iter().map(|i| s.ways(i, parts, &grid[i], &full, &bench, &first, &hinged)).collect()
        };
        for (c, (needs, opens, out, clear)) in cards.iter_mut().zip(found) {
            (c.needs, c.opens, c.out, c.clear) = (needs, opens, out, clear);
        }
        s.cards = cards;
        s
    }

    /// Parts that would leave with `i`, itself included: what hangs on nothing else. `on` says what
    /// is on the same whole, and `root` is the part that whole hangs from when it is off the car.
    fn along(&self, i: usize, root: Option<u32>, on: impl Fn(usize) -> bool) -> Vec<u32> {
        let mut seen = vec![false; self.turn.len()];
        // parts that come off later stay, whatever they hang on
        let mut todo: Vec<u32> = (0..self.turn.len() as u32).filter(|&k| k as usize != i && on(k as usize) && (root == Some(k) || self.turn[k as usize] > self.turn[i] && !self.follows(k as usize, i))).collect();
        todo.iter().for_each(|&k| seen[k as usize] = true);
        while let Some(k) = todo.pop() {
            for &j in &self.near[k as usize] {
                if j as usize != i && on(j as usize) && !std::mem::replace(&mut seen[j as usize], true) {
                    todo.push(j);
                }
            }
        }
        let mut out = vec![i as u32];
        let mut k = 0;
        while k < out.len() {
            for &j in &self.near[out[k] as usize] {
                if on(j as usize) && !seen[j as usize] && !out.contains(&j) {
                    out.push(j);
                }
            }
            k += 1;
        }
        out
    }

    /// Is `k` parted from `i` on the bench?
    fn follows(&self, k: usize, i: usize) -> bool {
        self.cards.get(k).is_some_and(|c| c.bench == Some(i as u32))
    }

    fn ways(&self, i: usize, parts: &[Piece], own: &[IVec3], full: &HashMap<IVec3, Vec<u32>>, bench: &[Option<u32>], first: &[f32], hinged: &[usize]) -> (Vec<u32>, Vec<u32>, Vec3, f32) {
        let n = parts.len();
        if let Some(h) = bench[i] {
            return (vec![h], vec![], Vec3::Y, 1.0);
        }
        let mut stays: Vec<bool> = vec![false; n];
        // what is held by something other than this part
        let mut todo: Vec<u32> = (0..n as u32).filter(|&k| k as usize != i && self.turn[k as usize] > self.turn[i] && bench[k as usize] != Some(i as u32)).collect();
        todo.iter().for_each(|&k| stays[k as usize] = true);
        while let Some(k) = todo.pop() {
            for &j in &self.near[k as usize] {
                if j as usize != i && bench[j as usize] != Some(i as u32) && !std::mem::replace(&mut stays[j as usize], true) {
                    todo.push(j);
                }
            }
        }
        let over = |k: usize| self.turn[k] < self.turn[i];
        let mut needs: Vec<u32> = self.near[i].iter().copied().filter(|&k| over(k as usize) && stays[k as usize]).collect();
        // which way is out
        let middle = own.iter().map(|b| centre(*b)).sum::<Vec3>() / own.len().max(1) as f32;
        let out = if middle.x >= 0.0 { 1 } else { -1 };
        let mine: HashSet<IVec3> = own.iter().copied().collect();
        let step = (own.len() / 500).max(1);
        let look: Vec<IVec3> = own.iter().copied().step_by(step).collect();
        let mut best: Option<(f32, IVec3, HashMap<u32, usize>)> = None;
        for d in [IVec3::Y, IVec3::X * out, IVec3::Z, IVec3::NEG_Z, IVec3::NEG_Y, IVec3::X * -out] {
            let mut hit: HashMap<u32, usize> = HashMap::new();
            let mut shut = 0usize;
            for b in &look {
                let mut met: Vec<u32> = vec![];
                for k in 2..LEG {
                    let q = *b + d * k;
                    if mine.contains(&q) {
                        continue;
                    }
                    for &j in full.get(&q).into_iter().flatten() {
                        if stays[j as usize] && !met.contains(&j) {
                            met.push(j);
                        }
                    }
                }
                shut += usize::from(met.iter().any(|&j| !over(j as usize)));
                met.iter().for_each(|j| *hit.entry(*j).or_default() += 1);
            }
            let share = shut as f32 / look.len().max(1) as f32;
            if best.as_ref().is_none_or(|b| share < b.0 - 0.04) {
                best = Some((share, d, hit));
            }
        }
        let (shut, way, hit) = best.unwrap_or((0.0, IVec3::Y, HashMap::new()));
        let mut opens: Vec<u32> = vec![];
        for (j, c) in hit {
            if (c as f32) < 0.06 * look.len() as f32 || !over(j as usize) {
                continue;
            }
            let j = bench[j as usize].unwrap_or(j);
            if !over(j as usize) || !stays[j as usize] {
                continue;
            }
            // anything that swings out of the way takes its own parts along
            let hung = hinged.iter().map(|&k| k as u32).find(|&k| k as usize != i && self.on_top(j, k, bench));
            match hung {
                Some(k) if parts[i].mass < 60.0 && over(k as usize) => opens.push(k),
                _ => needs.push(j),
            }
        }
        // out of the cabin through the nearest door
        if (5.3..5.9).contains(&first[i]) {
            let door = hinged.iter().copied().filter(|&k| lump_word(&parts[k].name, "door") && over(k) && stays[k]).min_by(|&a, &b| {
                let d = |k: usize| parts[k].mesh.points.iter().step_by(97).map(|p| p.distance_squared(middle)).fold(f32::MAX, f32::min);
                d(a).total_cmp(&d(b))
            });
            opens.extend(door.map(|k| k as u32));
        }
        for l in [&mut needs, &mut opens] {
            l.sort_unstable_by_key(|&k| self.turn[k as usize]);
            l.dedup();
        }
        opens.retain(|k| !needs.contains(k));
        (needs, opens, way.as_vec3(), 1.0 - shut)
    }

    /// Does `j` hang on `k`, or is it `k`?
    fn on_top(&self, j: u32, k: u32, bench: &[Option<u32>]) -> bool {
        if j == k || bench[j as usize] == Some(k) {
            return true;
        }
        self.turn[j as usize] < self.turn[k as usize] && self.near[j as usize].iter().all(|&m| m == k || bench[m as usize] == Some(k) || (self.turn[m as usize] < self.turn[k as usize] && self.near[m as usize].contains(&k)))
    }

    /// Page of the parts book and turn of a part by its name, when the book knows it. Low turns
    /// come off first.
    #[must_use]
    pub fn known(car: &str, name: &str) -> Option<(u8, f32)> {
        rules::look(car, name)
    }

    #[must_use]
    pub fn find(&self, name: &str) -> Option<u32> {
        self.cards.iter().position(|c| c.name == name).map(|k| k as u32)
    }

    /// The heading of a page of the book.
    #[must_use]
    pub fn page(code: u8) -> &'static str {
        rules::PAGES.iter().find(|p| p.0 == code).map_or("Other", |p| p.1)
    }

    /// The fasteners that let `part` go, counted by kind.
    #[must_use]
    pub fn undo(&self, part: u32) -> Vec<(Hold, usize)> {
        let mut n: std::collections::BTreeMap<Hold, usize> = std::collections::BTreeMap::new();
        for &k in &self.cards[part as usize].held {
            let f = self.fasteners[k as usize];
            let other = if f.a == part { f.b } else { f.a };
            // smaller things that came off before took theirs along
            if self.turn[other as usize] > self.turn[part as usize] || self.cards[part as usize].bench == Some(other) {
                *n.entry(f.hold).or_default() += 1;
            }
        }
        n.into_iter().collect()
    }
}

/// Where a part is while the car is being worked on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Place {
    Car,
    /// Off the car, still on this other part.
    With(u32),
    /// On its own.
    Off,
}

/// Why a part cannot move yet.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Stuck {
    /// These come first.
    First(Vec<u32>),
    /// It is there already.
    Done,
}

/// One car on the stands.
#[derive(Clone, Debug)]
pub struct Job<'a> {
    pub strip: &'a Strip,
    pub place: Vec<Place>,
}

impl<'a> Job<'a> {
    #[must_use]
    pub fn new(strip: &'a Strip) -> Self {
        Self { strip, place: vec![Place::Car; strip.cards.len()] }
    }

    /// Whole that a part belongs to: `None` is the car.
    fn whole(&self, i: u32) -> Option<u32> {
        match self.place[i as usize] {
            Place::Car => None,
            Place::With(h) => Some(h),
            Place::Off => Some(i),
        }
    }

    /// What still has to come off before this part can.
    #[must_use]
    pub fn first(&self, part: u32) -> Vec<u32> {
        let c = &self.strip.cards[part as usize];
        if c.bench.is_some() {
            return c.needs.iter().copied().filter(|&k| self.place[k as usize] == Place::Car).collect();
        }
        let w = self.whole(part);
        c.needs.iter().copied().filter(|&k| self.whole(k) == w).collect()
    }

    /// Take a part off. What hangs on nothing else comes along: a door brings its glass. Returns
    /// everything that came, the part itself first.
    /// # Errors
    /// When it is off already or other parts are in the way.
    pub fn take(&mut self, part: u32) -> Result<Vec<u32>, Stuck> {
        let w = self.whole(part);
        if self.place[part as usize] == Place::Off {
            return Err(Stuck::Done);
        }
        let first = self.first(part);
        if !first.is_empty() {
            return Err(Stuck::First(first));
        }
        let came = self.strip.along(part as usize, w, |k| self.whole(k as u32) == w);
        for &k in &came {
            self.place[k as usize] = Place::With(part);
        }
        self.place[part as usize] = Place::Off;
        Ok(came)
    }

    /// Put a part back where it belongs, with everything that is on it.
    /// # Errors
    /// When it is on already, or parts that go on before it are still off.
    pub fn refit(&mut self, part: u32) -> Result<Vec<u32>, Stuck> {
        if self.place[part as usize] != Place::Off {
            return Err(Stuck::Done);
        }
        let s = self.strip;
        let turn = |k: u32| s.turn[k as usize];
        // onto the bench part it is folded over, or onto whatever of its neighbours goes on earlier
        let on: Vec<u32> = match s.cards[part as usize].bench {
            Some(h) => vec![h],
            None => s.near[part as usize].iter().copied().filter(|&k| turn(k) > turn(part) && s.cards[k as usize].bench != Some(part)).collect(),
        };
        let mut missing: Vec<u32> = (0..s.cards.len() as u32).filter(|&k| k != part && s.cards[k as usize].needs.contains(&part) && self.place[k as usize] == Place::Off && s.cards[k as usize].bench != Some(part)).collect();
        // skins go back on their frames before the frame goes back on the car
        missing.extend((0..s.cards.len() as u32).filter(|&k| s.cards[k as usize].bench == Some(part) && self.whole(k) != Some(part)));
        let whole = match on.iter().map(|&k| self.whole(k)).collect::<Vec<_>>() {
            w if w.is_empty() => None,
            w if w.iter().all(|x| *x == w[0]) => w[0],
            // its neighbours are in different places: those off the car go on first
            _ => {
                missing.extend(on.iter().copied().filter(|&k| self.whole(k).is_some()));
                None
            }
        };
        if let (Some(h), Some(_)) = (s.cards[part as usize].bench, whole.is_none().then_some(())) {
            missing.push(h);
        }
        if !missing.is_empty() {
            missing.sort_unstable_by_key(|&k| std::cmp::Reverse(turn(k)));
            missing.dedup();
            return Err(Stuck::First(missing));
        }
        let came: Vec<u32> = (0..s.cards.len() as u32).filter(|&k| self.whole(k) == Some(part)).collect();
        for &k in &came {
            self.place[k as usize] = whole.map_or(Place::Car, Place::With);
        }
        Ok(came)
    }
}
