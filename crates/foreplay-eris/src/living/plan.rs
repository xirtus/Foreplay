//! Any map's streets and buildings, cut into quarters that people can live in.
//!
//! A game lists its junctions, roads, buildings and wild places in a [`Plan`].
//! [`Plan::cut`] makes neighborhoods of them, each with the streets it needs and
//! with every kind of shop and work that a town cannot do without. Where the map
//! names no baker, a house near the middle becomes one: [`Cut::places`] says what
//! every building is now, so that the game can hang out the right sign.

use crate::living::land::{Land, PlaceId, PlaceKind, Town};
use bevy_math::Vec2;
use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap};

/// A road between two junctions.
#[derive(Clone, Debug)]
pub struct Way {
    pub ends: [u32; 2],
    /// Points on it, ends included. Empty is straight.
    pub line: Vec<Vec2>,
    /// Metres per second. Ways for walkers only are left out.
    pub limit: f32,
    /// Kerb to kerb (m).
    pub width: f32,
}

/// A building, or a park.
#[derive(Clone, Debug)]
pub struct Lot {
    pub name: String,
    pub kind: PlaceKind,
    pub at: Vec2,
    /// Which part of the map it belongs to.
    pub district: u16,
    /// How many homes, offices or studios are in it, one above the other.
    pub spaces: u16,
}

/// Open country.
#[derive(Clone, Debug)]
pub struct Wild {
    pub name: String,
    pub kind: PlaceKind,
    pub at: Vec2,
    pub size: f32,
}

/// A map as Eris needs it.
#[derive(Clone, Debug, Default)]
pub struct Plan {
    pub junctions: Vec<Vec2>,
    pub ways: Vec<Way>,
    pub lots: Vec<Lot>,
    pub wilds: Vec<Wild>,
    /// Name of each district, and what a home costs there, 1 for the usual.
    pub districts: Vec<(String, f32)>,
}

/// One quarter of a plan.
#[derive(Clone, Debug)]
pub struct Cut {
    pub land: Land,
    /// For each place, the lot it is in. Wild places have none.
    pub places: Vec<Option<u32>>,
    pub centre: Vec2,
    pub size: f32,
}

/// What no town can do without, the most needed first, and whether it stands in
/// the middle or on the edge.
const NEEDS: [(PlaceKind, bool, &str); 10] = [
    (PlaceKind::Grocery, true, "Corner Grocery"),
    (PlaceKind::Diner, true, "The Blue Plate"),
    (PlaceKind::Chapel, true, "the chapel"),
    (PlaceKind::Mill, false, "the workshop"),
    (PlaceKind::Clinic, true, "the clinic"),
    (PlaceKind::Police, true, "the police station"),
    (PlaceKind::Bar, true, "The Last Button"),
    (PlaceKind::Garage, false, "Second Gear"),
    (PlaceKind::Mill, false, "the print shop"),
    (PlaceKind::Diner, true, "Pie Counter"),
];

/// A straight piece of a road.
#[derive(Clone, Copy)]
struct Piece {
    a: u32,
    b: u32,
    limit: f32,
    half: f32,
}

struct Net {
    nodes: Vec<Vec2>,
    pieces: Vec<Piece>,
    joins: Vec<Vec<u32>>,
    /// Pieces that hang together with most of the others.
    main: Vec<bool>,
}

impl Net {
    fn new(plan: &Plan) -> Self {
        let mut nodes = plan.junctions.clone();
        let mut pieces = Vec::new();
        for w in plan.ways.iter().filter(|w| w.limit > 0.0) {
            let mut a = w.ends[0];
            let inner = w.line.len().saturating_sub(2);
            for p in w.line.iter().skip(1).take(inner) {
                nodes.push(*p);
                let b = nodes.len() as u32 - 1;
                pieces.push(Piece {
                    a,
                    b,
                    limit: w.limit,
                    half: w.width * 0.5,
                });
                a = b;
            }
            let b = w.ends[1];
            pieces.push(Piece {
                a,
                b,
                limit: w.limit,
                half: w.width * 0.5,
            });
        }
        pieces.retain(|p| nodes[p.a as usize].distance(nodes[p.b as usize]) > 0.01);
        let mut joins = vec![Vec::new(); nodes.len()];
        for (i, p) in pieces.iter().enumerate() {
            joins[p.a as usize].push(i as u32);
            joins[p.b as usize].push(i as u32);
        }
        // The largest part that hangs together.
        let mut part = vec![0u32; nodes.len()];
        let mut sizes = vec![0usize];
        for n in 0..nodes.len() {
            if part[n] != 0 || joins[n].is_empty() {
                continue;
            }
            let id = sizes.len() as u32;
            let mut open = vec![n as u32];
            (part[n], _) = (id, sizes.push(0));
            while let Some(n) = open.pop() {
                for &r in &joins[n as usize] {
                    let p = pieces[r as usize];
                    sizes[id as usize] += 1;
                    let o = if p.a == n { p.b } else { p.a };
                    if part[o as usize] == 0 {
                        part[o as usize] = id;
                        open.push(o);
                    }
                }
            }
        }
        let best = (0..sizes.len()).max_by_key(|&i| sizes[i]).unwrap_or(0) as u32;
        let main = pieces.iter().map(|p| part[p.a as usize] == best).collect();
        Self {
            nodes,
            pieces,
            joins,
            main,
        }
    }

    /// The nearest road to `p` that leads anywhere, and how far along it.
    fn nearest(&self, p: Vec2) -> Option<(u32, f32)> {
        let mut best: Option<(f32, u32, f32)> = None;
        for (i, r) in self
            .pieces
            .iter()
            .enumerate()
            .filter(|(i, _)| self.main[*i])
        {
            let (a, b) = (self.nodes[r.a as usize], self.nodes[r.b as usize]);
            let long = a.distance(b);
            let along = ((p - a).dot(b - a) / long).clamp(0.0, long);
            let d = p.distance_squared(a.lerp(b, along / long));
            if best.is_none_or(|b| d < b.0) {
                best = Some((d, i as u32, along));
            }
        }
        best.map(|b| (b.1, b.2))
    }

    /// From every node the piece that leads back to `from`.
    fn back_to(&self, from: u32) -> Vec<u32> {
        let mut back = vec![u32::MAX; self.nodes.len()];
        let mut far = vec![f32::MAX; self.nodes.len()];
        let mut open = BinaryHeap::from([(Reverse(0u64), from)]);
        far[from as usize] = 0.0;
        while let Some((Reverse(d), n)) = open.pop() {
            if d > (far[n as usize] * 100.0) as u64 {
                continue;
            }
            for &r in &self.joins[n as usize] {
                let p = self.pieces[r as usize];
                let o = if p.a == n { p.b } else { p.a };
                let long = self.nodes[n as usize].distance(self.nodes[o as usize]);
                let new = far[n as usize] + long;
                if new < far[o as usize] {
                    (far[o as usize], back[o as usize]) = (new, r);
                    open.push((Reverse((new * 100.0) as u64), o));
                }
            }
        }
        back
    }
}

impl Plan {
    fn homes(&self, lot: u32) -> usize {
        let l = &self.lots[lot as usize];
        match l.kind {
            PlaceKind::Home => l.spaces.max(1) as usize,
            _ => 0,
        }
    }

    fn middle(&self, lots: &[u32]) -> Vec2 {
        let sum: Vec2 = lots.iter().map(|&l| self.lots[l as usize].at).sum();
        sum / lots.len().max(1) as f32
    }

    /// Halves a group across its longer side until each part is small enough.
    fn split(&self, mut lots: Vec<u32>, homes: usize, out: &mut Vec<Vec<u32>>) {
        let all: usize = lots.iter().map(|&l| self.homes(l)).sum();
        if all * 2 <= homes * 3 || lots.len() < 2 {
            out.push(lots);
            return;
        }
        let at = |l: u32| self.lots[l as usize].at;
        let low = lots.iter().fold(Vec2::MAX, |m, &l| m.min(at(l)));
        let high = lots.iter().fold(Vec2::MIN, |m, &l| m.max(at(l)));
        let wide = (high - low).x > (high - low).y;
        let key = |l: u32| if wide { at(l).x } else { at(l).y };
        lots.sort_by(|&a, &b| key(a).total_cmp(&key(b)).then(a.cmp(&b)));
        let mut half = 0;
        let cut = lots.iter().position(|&l| {
            half += self.homes(l);
            half * 2 >= all
        });
        let rest = lots.split_off((cut.unwrap_or(0) + 1).min(lots.len() - 1));
        self.split(lots, homes, out);
        self.split(rest, homes, out);
    }

    /// Quarters of about `homes` homes. Each keeps to one district, unless that is
    /// too small to live on its own.
    pub fn cut(&self, homes: usize) -> Vec<Cut> {
        let net = Net::new(self);
        let mut districts = BTreeMap::<u16, Vec<u32>>::new();
        for (i, l) in self.lots.iter().enumerate() {
            districts.entry(l.district).or_default().push(i as u32);
        }
        let mut groups = Vec::new();
        for lots in districts.into_values() {
            self.split(lots, homes, &mut groups);
        }
        // A hamlet joins the nearest neighbors.
        let count = |g: &[u32]| g.iter().map(|&l| self.homes(l)).sum::<usize>();
        while groups.len() > 1 {
            let Some(small) = (0..groups.len()).find(|&i| count(&groups[i]) * 3 < homes) else {
                break;
            };
            let g = groups.remove(small);
            let at = self.middle(&g);
            let far = |o: &Vec<u32>| self.middle(o).distance_squared(at);
            if let Some(near) = groups.iter_mut().min_by(|a, b| far(a).total_cmp(&far(b))) {
                near.extend(g);
            }
        }
        // Every wild place belongs to the quarter it lies behind.
        let middles: Vec<Vec2> = groups.iter().map(|g| self.middle(g)).collect();
        let mut wild = vec![Vec::new(); groups.len()];
        for w in &self.wilds {
            let near = (0..groups.len()).min_by(|&a, &b| {
                let far = |i: usize| middles[i].distance_squared(w.at);
                far(a).total_cmp(&far(b))
            });
            if let Some(i) = near {
                wild[i].push(w);
            }
        }
        let quarters = groups.iter().zip(wild).zip(&middles);
        quarters
            .filter_map(|((g, w), &m)| self.quarter(&net, g, &w, m))
            .collect()
    }

    /// What each building of a group is used for.
    fn uses(&self, lots: &[u32], centre: Vec2) -> BTreeMap<u32, (PlaceKind, String)> {
        let mut uses: BTreeMap<u32, (PlaceKind, String)> = lots
            .iter()
            .map(|&l| {
                let lot = &self.lots[l as usize];
                (l, (lot.kind, lot.name.clone()))
            })
            .collect();
        // Houses, from the middle outwards. In one with flats the shop goes on the
        // ground floor.
        let mut free: Vec<u32> = lots
            .iter()
            .copied()
            .filter(|&l| self.homes(l) > 0)
            .collect();
        let far = |l: u32| self.lots[l as usize].at.distance_squared(centre);
        free.sort_by(|&a, &b| far(a).total_cmp(&far(b)).then(a.cmp(&b)));
        let mut had = BTreeMap::<PlaceKind, usize>::new();
        for (kind, middle, name) in NEEDS {
            let need = had.entry(kind).or_insert(0);
            *need += 1;
            let there = uses.values().filter(|u| u.0 == kind).count();
            // Most of them stay homes.
            let left: usize = free.iter().map(|&l| self.homes(l)).sum();
            if there >= *need || left < 8 {
                continue;
            }
            let at = if middle { 0 } else { free.len() - 1 };
            uses.insert(free.remove(at), (kind, name.to_string()));
        }
        uses
    }

    fn quarter(&self, net: &Net, lots: &[u32], wilds: &[&Wild], centre: Vec2) -> Option<Cut> {
        let uses = self.uses(lots, centre);
        let hub = net.nearest(centre)?.0;
        let hub = net.pieces[hub as usize].a;
        let back = net.back_to(hub);
        // The streets they stand on, and the way from each to the middle.
        let mut roads = BTreeMap::<u32, u32>::new();
        let mut spots = Vec::new();
        let ends = lots
            .iter()
            .map(|&l| self.lots[l as usize].at)
            .chain(wilds.iter().map(|w| w.at));
        for at in ends {
            let (r, along) = net.nearest(at)?;
            spots.push((r, along));
            roads.insert(r, 0);
            let mut n = net.pieces[r as usize].a;
            while back[n as usize] != u32::MAX {
                let r = back[n as usize];
                roads.insert(r, 0);
                let p = net.pieces[r as usize];
                n = if p.a == n { p.b } else { p.a };
            }
        }
        let mut land = Land::default();
        let mut nodes = BTreeMap::new();
        for (r, new) in &mut roads {
            let p = net.pieces[*r as usize];
            let [a, b] = [p.a, p.b].map(|n| {
                *nodes.entry(n).or_insert_with(|| {
                    land.nodes.push(net.nodes[n as usize]);
                    land.nodes.len() as u32 - 1
                })
            });
            *new = land.road(a, b, p.limit);
            land.roads[*new as usize].half = p.half;
        }
        let mut places = Vec::new();
        let put = |land: &mut Land, at: Vec2, spot: (u32, f32), kind, name| -> PlaceId {
            let id = land.place(kind, name, 0, roads[&spot.0], spot.1, 0.0);
            land.places[id as usize].pos = at;
            id
        };
        for (&l, &spot) in lots.iter().zip(&spots) {
            let lot = &self.lots[l as usize];
            let (kind, name) = uses[&l].clone();
            let n = lot.spaces.max(1);
            if n < 2 {
                put(&mut land, lot.at, spot, kind, name);
                places.push(Some(l));
                continue;
            }
            let what = if lot.kind == PlaceKind::Home {
                "flat"
            } else {
                "floor"
            };
            let flats: Vec<_> = (0..n)
                .map(|i| match i {
                    0 if kind != lot.kind => (0, kind, name.clone()),
                    _ => (i, lot.kind, format!("{what} {}, {}", i + 1, lot.name)),
                })
                .collect();
            let h = land.house(&lot.name, 0, roads[&spot.0], spot.1, 0.0, &flats);
            for p in land.houses[h as usize].places.clone() {
                land.places[p as usize].pos = lot.at;
                places.push(Some(l));
            }
        }
        for (w, &spot) in wilds.iter().zip(&spots[lots.len()..]) {
            let id = put(&mut land, w.at, spot, w.kind, w.name.clone());
            land.places[id as usize].size = w.size;
            places.push(None);
        }
        let district = self.lots[*lots.first()? as usize].district;
        let (name, worth) = self
            .districts
            .get(district as usize)
            .cloned()
            .unwrap_or(("the town".into(), 1.0));
        let many = land.places.len() as PlaceId;
        land.towns.push(Town {
            name,
            worth,
            places: 0..many,
        });
        land.finish();
        let far = |l: &u32| self.lots[*l as usize].at.distance(centre);
        Some(Cut {
            land,
            places,
            centre,
            size: lots.iter().map(far).fold(0.0, f32::max),
        })
    }
}
