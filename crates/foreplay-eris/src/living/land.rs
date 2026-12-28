//! The ground the world lives on: streets, buildings, wild places and water.
//!
//! A [`Land`] holds any number of towns. Each has a grid of streets, shops,
//! homes, a farm at the edge, and wild country with one waterhole that people
//! and animals share. A game with its own map fills in the same few lists.

use crate::living::nature::Small;
use crate::living::rng::Rng;
use bevy_math::Vec2;
use std::collections::BTreeMap;
use std::collections::BinaryHeap;

pub type PlaceId = u32;
pub type NodeId = u32;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PlaceKind {
    Home,
    Diner,
    Grocery,
    Garage,
    Farm,
    Mill,
    Bar,
    Clinic,
    Police,
    /// Gives out soup and beds.
    Chapel,
    College,
    Office,
    Lab,
    /// For whoever has something to make.
    Studio,
    Hotel,
    Park,
    Waterhole,
    Meadow,
    Woods,
    Ridge,
    /// Rocks and beaches at the sea where seals rest.
    Rocks,
    Kelp,
    /// The sea near the shore, and over the canyon.
    Shallows,
    Deep,
    /// Beyond the map, for whoever is away. Nobody meets there.
    Offshore,
}

impl PlaceKind {
    pub(crate) const COUNT: usize = 25;

    pub fn wild(self) -> bool {
        matches!(
            self,
            Self::Waterhole | Self::Meadow | Self::Woods | Self::Ridge
        ) || self.sea()
    }

    pub fn sea(self) -> bool {
        matches!(
            self,
            Self::Rocks | Self::Kelp | Self::Shallows | Self::Deep | Self::Offshore
        )
    }

    /// Whoever is there is not inside a building.
    pub fn open_air(self) -> bool {
        self.wild() || matches!(self, Self::Park | Self::Farm)
    }

    /// The most grazing it carries (kg).
    fn grass(self) -> f32 {
        match self {
            Self::Meadow => 2600.0,
            Self::Woods => 1400.0,
            Self::Waterhole => 700.0,
            Self::Ridge => 500.0,
            Self::Park => 160.0,
            Self::Farm => 400.0,
            _ => 0.0,
        }
    }

    /// Places where somebody can hide, or be robbed without being seen.
    pub fn cover(self) -> f32 {
        match self {
            Self::Woods | Self::Kelp => 0.9,
            Self::Ridge => 0.7,
            Self::Park => 0.35,
            Self::Meadow | Self::Waterhole => 0.25,
            _ => 0.1,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Place {
    pub name: String,
    pub kind: PlaceKind,
    pub town: u16,
    pub pos: Vec2,
    /// The road it stands on, and how far along it from `a` (m).
    pub road: u32,
    pub along: f32,
    /// Grazing left, in kilograms, and the most the ground can carry.
    pub grass: f32,
    pub grass_max: f32,
    /// Scraps an animal can get at (kg).
    pub scraps: f32,
    /// Mice and fish.
    pub small: Small,
    /// How far from the middle those who are here spread out (m).
    pub size: f32,
    /// The building it is part of, in [`Land::houses`], and how high up.
    pub house: Option<u32>,
    pub floor: u16,
    /// Who is here now.
    pub here: Vec<u32>,
}

/// One place of a game's own map, for [`Land::country`].
#[derive(Clone, Copy, Debug)]
pub struct Spot<'a> {
    pub kind: PlaceKind,
    pub name: &'a str,
    pub pos: Vec2,
    /// How far from the middle animals spread out (m).
    pub size: f32,
}

/// A two-way road between two junctions.
#[derive(Clone, Copy, Debug)]
pub struct Road {
    pub a: NodeId,
    pub b: NodeId,
    pub length: f32,
    /// Metres per second.
    pub limit: f32,
    /// From the middle to the kerb (m).
    pub half: f32,
}

impl Road {
    /// How far from the middle cars drive.
    pub(crate) fn lane(&self) -> f32 {
        (self.half * 0.4).min(2.0)
    }

    /// How far from the middle somebody walks: everybody keeps a line of their own on
    /// the pavement, and in an alley too narrow for one, inside it.
    pub(crate) fn walk(&self, id: u32) -> f32 {
        let own = (id * 7 % 10) as f32 / 10.0;
        if self.half < 2.5 {
            (self.half - 0.6 - own).max(0.3)
        } else {
            self.half + 0.5 + 1.2 * own
        }
    }
}

/// A building with several places in it.
#[derive(Clone, Debug)]
pub struct House {
    pub name: String,
    pub places: std::ops::Range<PlaceId>,
}

#[derive(Clone, Debug)]
pub struct Town {
    pub name: String,
    /// What a home here costs, as a multiple of the usual.
    pub worth: f32,
    pub places: std::ops::Range<u32>,
}

/// One stretch of a journey along a road, from `s0` to `s1` measured from `a`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Leg {
    pub road: u32,
    pub s0: f32,
    pub s1: f32,
}

impl Leg {
    pub fn length(self) -> f32 {
        (self.s1 - self.s0).abs()
    }
}

#[derive(Clone, Debug, Default)]
pub struct Land {
    pub nodes: Vec<Vec2>,
    pub roads: Vec<Road>,
    pub places: Vec<Place>,
    pub towns: Vec<Town>,
    pub houses: Vec<House>,
    /// Roads that meet at each node.
    pub joins: Vec<Vec<u32>>,
    /// For each destination node asked for so far: the road to take from every other node.
    ways: Vec<Option<Box<[u32]>>>,
    /// Precomputed nearest place of each kind in the same town, indexed by `[at][kind]`.
    near_tbl: Vec<[PlaceId; PlaceKind::COUNT]>,
    /// Derived per-town place lists grouped by kind (zero linear scans in `in_town`).
    kind_ids: Vec<PlaceId>,
    kind_ranges: Vec<[[u32; 2]; PlaceKind::COUNT]>,
}

const NOWHERE: u32 = u32::MAX;
const SHOPS: [(PlaceKind, [&str; 6]); 12] = [
    (
        PlaceKind::Diner,
        [
            "Dot's Diner",
            "The Blue Plate",
            "Lucky Spoon",
            "Hash House",
            "Night Owl Diner",
            "Two Eggs",
        ],
    ),
    (
        PlaceKind::Grocery,
        [
            "Corner Grocery",
            "Fair Price",
            "Pantry & Sons",
            "Green Basket",
            "Mercer's",
            "The Larder",
        ],
    ),
    (
        PlaceKind::Garage,
        [
            "Torque Garage",
            "Ratchet's",
            "Good as New",
            "The Pit",
            "Second Gear",
            "Spanner Bros",
        ],
    ),
    (
        PlaceKind::Mill,
        [
            "the paper mill",
            "the saw mill",
            "the cannery",
            "the brickworks",
            "the bottling plant",
            "the foundry",
        ],
    ),
    (
        PlaceKind::Bar,
        [
            "The Loose Thread",
            "The Last Button",
            "The Crooked Hem",
            "Velvet Rope",
            "The Snag",
            "Needle's Eye",
        ],
    ),
    (PlaceKind::Clinic, ["the clinic"; 6]),
    (PlaceKind::Police, ["the police station"; 6]),
    (PlaceKind::Chapel, ["the chapel"; 6]),
    (PlaceKind::Park, ["the park"; 6]),
    (
        PlaceKind::Mill,
        [
            "the warehouse",
            "the freight yard",
            "the laundry",
            "the print shop",
            "the depot",
            "the tannery",
        ],
    ),
    (
        PlaceKind::Diner,
        [
            "Noodle Bar",
            "Pie Counter",
            "Taco Window",
            "Soup & Such",
            "The Grill",
            "Bread & Butter",
        ],
    ),
    (PlaceKind::College, ["the college"; 6]),
];
const TOWNS: [&str; 12] = [
    "Selvedge",
    "Bobbin Creek",
    "Twill",
    "Gingham",
    "Calico Falls",
    "Herringbone",
    "Paisley",
    "Corduroy",
    "Muslin",
    "Tweed Hollow",
    "Chambray",
    "Seersucker",
];
const STREETS: [&str; 8] = [
    "Elm", "Canal", "Mercy", "Mill", "Orchard", "Station", "Church", "Lake",
];

/// The name of a town, or of one quarter of a city.
pub fn quarter_name(i: usize) -> String {
    const PARTS: [&str; 12] = [
        "", "North ", "South ", "East ", "West ", "Old ", "New ", "Upper ", "Lower ", "Little ",
        "Great ", "Far ",
    ];
    let name = format!("{}{}", PARTS[i / 12 % 12], TOWNS[i % 12]);
    match i / 144 {
        0 => name,
        n => format!("{name} {}", n + 1),
    }
}

impl Land {
    /// `towns` towns with `homes` homes each, joined by country roads.
    pub fn grow(seed: u64, towns: usize, homes: usize) -> Self {
        let mut land = Self::default();
        let mut rng = Rng::new(seed ^ 0x1a4d);
        let wide = (towns as f32).sqrt().ceil().max(1.0) as usize;
        let mut gates: Vec<(NodeId, NodeId)> = Vec::new();
        for t in 0..towns {
            let at = Vec2::new((t % wide) as f32 * 2600.0, (t / wide) as f32 * 2600.0);
            gates.push(land.town(&mut rng, t, homes, at, true));
        }
        for t in 0..towns {
            if t % wide + 1 < wide && t + 1 < towns {
                land.road(gates[t].1, gates[t + 1].0, 22.0);
            }
            if t + wide < towns {
                land.road(gates[t].0, gates[t + wide].1, 22.0);
            }
        }
        land.finish();
        land
    }

    /// One neighborhood of a city, number `i`. Its south-west corner stands at `at`.
    /// `edge` gives it a farm, woods and water.
    pub fn quarter(seed: u64, i: usize, homes: usize, at: Vec2, edge: bool) -> Self {
        let mut land = Self::default();
        let mut rng = Rng::new(seed ^ 0x1a4d ^ (i as u64) << 24);
        land.town(&mut rng, i, homes, at, edge);
        land.finish();
        land
    }

    /// Streets from west to east and from south to north for so many homes.
    fn grid(homes: usize) -> (usize, usize) {
        // Two lots a side on every block.
        let lots = homes + SHOPS.len() + 1;
        let cols = (((lots as f32 / 8.0).sqrt() * 1.3).ceil() as usize).max(3);
        let mut rows = 3;
        while (cols - 1) * rows * 4 + cols * (rows - 1) * 2 < lots {
            rows += 1;
        }
        (cols, rows)
    }

    /// How much room a quarter takes, with the street to the next one (m).
    pub fn span(homes: usize) -> Vec2 {
        let (cols, rows) = Self::grid(homes);
        Vec2::new(cols as f32 * 118.0, rows as f32 * 96.0)
    }

    /// Call once every road is in, when a game builds its own land.
    pub fn finish(&mut self) {
        self.joins = vec![Vec::new(); self.nodes.len()];
        for (i, r) in self.roads.iter().enumerate() {
            self.joins[r.a as usize].push(i as u32);
            self.joins[r.b as usize].push(i as u32);
        }
        self.ways = vec![None; self.nodes.len()];
    }

    /// Precomputes nearest-place and per-kind slice tables for small static maps
    /// so place lookups never scan all places linearly.
    pub(crate) fn warm_places(&mut self) {
        if self.places.len() <= 512 {
            let mut tbl = vec![[NOWHERE; PlaceKind::COUNT]; self.places.len()];
            for (at, row) in tbl.iter_mut().enumerate() {
                let pl_at = &self.places[at];
                let here = pl_at.pos;
                let range = self.towns[pl_at.town as usize].places.clone();
                let mut best_d = [f32::INFINITY; PlaceKind::COUNT];
                for p in range {
                    let pl = &self.places[p as usize];
                    let k = pl.kind as usize;
                    let d = pl.pos.distance_squared(here);
                    if d.total_cmp(&best_d[k]).is_lt() {
                        best_d[k] = d;
                        row[k] = p;
                    }
                }
            }
            self.near_tbl = tbl;
            let mut kind_ids = vec![0u32; self.places.len()];
            let mut kind_ranges = vec![[[0u32; 2]; PlaceKind::COUNT]; self.towns.len()];
            let mut out = 0u32;
            for (ti, t) in self.towns.iter().enumerate() {
                let mut counts = [0u32; PlaceKind::COUNT];
                for p in t.places.clone() {
                    counts[self.places[p as usize].kind as usize] += 1;
                }
                let mut cursor = [0u32; PlaceKind::COUNT];
                for k in 0..PlaceKind::COUNT {
                    let start = out;
                    out += counts[k];
                    kind_ranges[ti][k] = [start, out];
                    cursor[k] = start;
                }
                for p in t.places.clone() {
                    let k = self.places[p as usize].kind as usize;
                    let dst = cursor[k];
                    kind_ids[dst as usize] = p;
                    cursor[k] = dst + 1;
                }
            }
            self.kind_ids = kind_ids;
            self.kind_ranges = kind_ranges;
        }
    }

    /// Precomputes shortest-path and nearest-place tables for small static maps
    /// so cloned quarters never rebuild Dijkstra tables or scan places linearly.
    pub(crate) fn warm_ways(&mut self) {
        if self.nodes.len() <= 256 {
            for to in 0..self.nodes.len() as NodeId {
                self.ensure_way(to);
            }
        }
        self.warm_places();
    }

    /// Reuses precomputed Dijkstra `ways` from `src` when the road graph matches
    /// bit-for-bit, otherwise computes them, then builds per-quarter place tables.
    pub(crate) fn warm_ways_from(&mut self, src: &Land) {
        let same_roads = self.nodes.len() == src.nodes.len()
            && self.roads.len() == src.roads.len()
            && self.roads.iter().zip(&src.roads).all(|(a, b)| {
                a.a == b.a && a.b == b.b && a.length == b.length && a.limit == b.limit
            });
        if same_roads && src.ways.len() == self.nodes.len() && src.ways.iter().all(Option::is_some)
        {
            self.ways = src.ways.clone();
        } else if self.nodes.len() <= 256 {
            for to in 0..self.nodes.len() as NodeId {
                self.ensure_way(to);
            }
        }
        self.warm_places();
    }

    /// Direct slice of places of `kind` in `town` when `warm_ways` / `warm_places` has run.
    #[inline]
    pub(crate) fn in_town_slice(&self, town: u16, kind: PlaceKind) -> Option<&[PlaceId]> {
        let ranges = self.kind_ranges.get(town as usize)?;
        let [s, e] = ranges[kind as usize];
        Some(&self.kind_ids[s as usize..e as usize])
    }

    pub(crate) fn nearest_cached(
        &self,
        at: PlaceId,
        town: u16,
        kind: PlaceKind,
    ) -> Option<Option<PlaceId>> {
        let row = self.near_tbl.get(at as usize)?;
        if self.places[at as usize].town != town {
            return None;
        }
        let p = row[kind as usize];
        Some((p != NOWHERE).then_some(p))
    }

    pub fn road(&mut self, a: NodeId, b: NodeId, limit: f32) -> u32 {
        let length = self.nodes[a as usize].distance(self.nodes[b as usize]);
        self.roads.push(Road {
            a,
            b,
            length,
            limit,
            half: 5.0,
        });
        self.roads.len() as u32 - 1
    }

    /// Puts a place `side` metres to the side of a road, `along` metres from its start.
    /// Wild country made of a game's own places, without roads or people. Name at least
    /// one woods, one meadow, one ridge and one waterhole, or whoever needs them is missing.
    pub fn country(name: &str, spots: &[Spot]) -> Self {
        let mut land = Self::default();
        for s in spots {
            let grass_max = s.kind.grass();
            land.places.push(Place {
                name: s.name.into(),
                kind: s.kind,
                town: 0,
                pos: s.pos,
                road: NOWHERE,
                along: 0.0,
                grass: grass_max * 0.8,
                grass_max,
                scraps: 0.0,
                small: Small::of(s.kind),
                size: s.size,
                house: None,
                floor: 0,
                here: Vec::new(),
            });
        }
        land.towns.push(Town {
            name: name.into(),
            worth: 1.0,
            places: 0..spots.len() as u32,
        });
        land
    }

    pub fn place(
        &mut self,
        kind: PlaceKind,
        name: String,
        town: u16,
        road: u32,
        along: f32,
        side: f32,
    ) -> PlaceId {
        let foot = self.on_road(road, along);
        let r = self.roads[road as usize];
        let ahead = (self.nodes[r.b as usize] - self.nodes[r.a as usize]).normalize_or_zero();
        let grass_max = kind.grass();
        self.places.push(Place {
            name,
            kind,
            town,
            pos: foot + ahead.perp() * side,
            road,
            along,
            grass: grass_max * 0.8,
            grass_max,
            scraps: 0.0,
            small: Small::of(kind),
            size: if kind.wild() { 58.0 } else { 5.5 },
            house: None,
            floor: 0,
            here: Vec::new(),
        });
        self.places.len() as u32 - 1
    }

    /// A building with a space on each entry of `spaces`: floor, kind and name.
    /// Every space is a place of its own, with its own rent and people.
    pub fn house(
        &mut self,
        name: &str,
        town: u16,
        road: u32,
        along: f32,
        side: f32,
        spaces: &[(u16, PlaceKind, String)],
    ) -> u32 {
        let first = self.places.len() as PlaceId;
        let house = self.houses.len() as u32;
        for (floor, kind, name) in spaces {
            let p = self.place(*kind, name.clone(), town, road, along, side);
            let p = &mut self.places[p as usize];
            (p.house, p.floor) = (Some(house), *floor);
        }
        self.houses.push(House {
            name: name.into(),
            places: first..self.places.len() as PlaceId,
        });
        house
    }

    fn town(
        &mut self,
        rng: &mut Rng,
        t: usize,
        homes: usize,
        at: Vec2,
        country: bool,
    ) -> (NodeId, NodeId) {
        let first = self.places.len() as u32;
        let shops = SHOPS.len() + 1;
        let (cols, rows) = Self::grid(homes);
        let node0 = self.nodes.len() as u32;
        for y in 0..rows {
            for x in 0..cols {
                self.nodes
                    .push(at + Vec2::new(x as f32 * 118.0, y as f32 * 96.0));
            }
        }
        let node = |x: usize, y: usize| node0 + (y * cols + x) as u32;
        let mut free: Vec<(u32, f32, f32)> = Vec::new();
        for y in 0..rows {
            for x in 0..cols {
                if x + 1 < cols {
                    let r = self.road(node(x, y), node(x + 1, y), 11.0);
                    for along in [34.0, 84.0] {
                        for side in [-17.0, 17.0] {
                            free.push((r, along, side));
                        }
                    }
                }
                if y + 1 < rows {
                    let r = self.road(node(x, y), node(x, y + 1), 11.0);
                    free.push((r, 48.0, -17.0));
                    free.push((r, 48.0, 17.0));
                }
            }
        }
        // Shops go near the middle, homes around them.
        let middle = at + Vec2::new((cols - 1) as f32 * 59.0, (rows - 1) as f32 * 48.0);
        free.sort_by(|a, b| {
            let d = |l: &(u32, f32, f32)| self.on_road(l.0, l.1).distance_squared(middle);
            d(a).total_cmp(&d(b))
                .then(a.0.cmp(&b.0))
                .then(a.2.total_cmp(&b.2))
        });
        let tn = self.towns.len() as u16;
        for (i, (kind, names)) in SHOPS.iter().enumerate() {
            let (road, along, side) = free[i * 2 % (shops * 2).min(free.len())];
            self.place(*kind, names[t % 6].to_string(), tn, road, along, side);
        }
        // The one big building, with a bit of everything in it.
        let (road, along, side) = free[SHOPS.len() * 2];
        let firm = [
            "Thimble", "Bodkin", "Selvage", "Tailor's", "Spool", "Gusset",
        ][t % 6];
        let at = format!("{firm} House");
        let mut spaces = vec![
            (0, PlaceKind::Hotel, format!("the {firm} Hotel")),
            (2, PlaceKind::Office, format!("{firm} Insurance")),
            (3, PlaceKind::Lab, format!("the lab in {at}")),
        ];
        spaces.extend(["4A", "4B", "4C"].map(|n| (4, PlaceKind::Studio, format!("studio {n}"))));
        for floor in 5..5 + (homes as u16 / 12).min(20) {
            spaces.push((floor, PlaceKind::Home, format!("flat {floor}, {at}")));
        }
        self.house(&at, tn, road, along, side, &spaces);
        let used: Vec<usize> = (0..shops).map(|i| i * 2).collect();
        let mut number = 1;
        for (i, &(road, along, side)) in free.iter().enumerate() {
            if number > homes {
                break;
            }
            if used.contains(&i) {
                continue;
            }
            let street = STREETS[(road as usize * 7 + t) % 8];
            self.place(
                PlaceKind::Home,
                format!(
                    "{} {street} Street",
                    number * 2 + side.signum() as usize % 2
                ),
                tn,
                road,
                along,
                side,
            );
            number += 1;
        }
        if country {
            self.outskirts(rng, t, tn, node(cols / 2, 0), node(cols - 1, rows / 2));
        }
        self.towns.push(Town {
            name: quarter_name(t),
            worth: 1.0,
            places: first..self.places.len() as u32,
        });
        (node(0, 0), node(cols - 1, rows - 1))
    }

    /// The country beyond the last houses.
    fn outskirts(&mut self, rng: &mut Rng, t: usize, tn: u16, south: NodeId, east: NodeId) {
        // The country: a road south past the water, another out to the farm.
        let p = self.nodes[south as usize];
        let bend = self.push(p + Vec2::new(-30.0, -230.0));
        let lake = self.push(p + Vec2::new(60.0, -520.0));
        let end = self.push(p + Vec2::new(40.0, -900.0));
        let r0 = self.road(south, bend, 17.0);
        let r1 = self.road(bend, lake, 17.0);
        let r2 = self.road(lake, end, 17.0);
        let farm = self.push(self.nodes[east as usize] + Vec2::new(420.0, 30.0));
        let r3 = self.road(east, farm, 17.0);
        let j = |rng: &mut Rng| rng.range(-25.0, 25.0);
        self.place(
            PlaceKind::Farm,
            [
                "Hollis Farm",
                "Two Oaks Farm",
                "Barley Farm",
                "Low Field Farm",
            ][t % 4]
                .into(),
            tn,
            r3,
            360.0,
            55.0,
        );
        self.place(
            PlaceKind::Waterhole,
            "the waterhole".into(),
            tn,
            r1,
            235.0,
            95.0 + j(rng) * 0.3,
        );
        self.place(
            PlaceKind::Meadow,
            "the near meadow".into(),
            tn,
            r0,
            150.0,
            -190.0 + j(rng),
        );
        self.place(
            PlaceKind::Meadow,
            "the long meadow".into(),
            tn,
            r2,
            120.0,
            260.0 + j(rng),
        );
        self.place(
            PlaceKind::Meadow,
            "the hay field".into(),
            tn,
            r3,
            200.0,
            -170.0 + j(rng),
        );
        self.place(
            PlaceKind::Woods,
            "the pine woods".into(),
            tn,
            r1,
            190.0,
            -230.0 + j(rng),
        );
        self.place(
            PlaceKind::Woods,
            "the birch woods".into(),
            tn,
            r2,
            250.0,
            -210.0 + j(rng),
        );
        self.place(
            PlaceKind::Woods,
            "the creek thicket".into(),
            tn,
            r1,
            90.0,
            280.0 + j(rng),
        );
        self.place(
            PlaceKind::Ridge,
            "the ridge".into(),
            tn,
            r2,
            360.0,
            330.0 + j(rng),
        );
    }

    fn push(&mut self, p: Vec2) -> NodeId {
        self.nodes.push(p);
        self.nodes.len() as u32 - 1
    }

    pub fn on_road(&self, road: u32, along: f32) -> Vec2 {
        let r = self.roads[road as usize];
        self.nodes[r.a as usize].lerp(self.nodes[r.b as usize], along / r.length.max(0.01))
    }

    pub fn in_town(&self, town: u16, kind: PlaceKind) -> impl Iterator<Item = PlaceId> + '_ {
        if let Some(ranges) = self.kind_ranges.get(town as usize) {
            let [s, e] = ranges[kind as usize];
            InTown::Slice(self.kind_ids[s as usize..e as usize].iter().copied())
        } else {
            InTown::Scan {
                places: &self.places,
                range: self.towns[town as usize].places.clone(),
                kind,
            }
        }
    }

    pub fn far_end(&self, road: u32, from: NodeId) -> NodeId {
        let r = self.roads[road as usize];
        if r.a == from { r.b } else { r.a }
    }

    fn ensure_way(&mut self, to: NodeId) {
        if self.ways[to as usize].is_none() {
            let mut best = vec![f32::INFINITY; self.nodes.len()];
            let mut take = vec![NOWHERE; self.nodes.len()];
            let mut open = BinaryHeap::new();
            best[to as usize] = 0.0;
            open.push(Near(0.0, to));
            while let Some(Near(t, n)) = open.pop() {
                if t > best[n as usize] {
                    continue;
                }
                for &r in &self.joins[n as usize] {
                    let road = self.roads[r as usize];
                    let next = self.far_end(r, n);
                    let t = t + road.length / road.limit + 4.0;
                    if t < best[next as usize] {
                        best[next as usize] = t;
                        take[next as usize] = r;
                        open.push(Near(t, next));
                    }
                }
            }
            self.ways[to as usize] = Some(take.into_boxed_slice());
        }
    }

    /// The way by road that costs least, where `cost` says how much worse than its
    /// length a road is. For whoever wants to go round something.
    pub fn route_round(&self, from: PlaceId, to: PlaceId, cost: impl Fn(u32) -> f32) -> Vec<Leg> {
        let (f, t) = (&self.places[from as usize], &self.places[to as usize]);
        if f.road == t.road {
            return Vec::new();
        }
        let (rf, rt) = (self.roads[f.road as usize], self.roads[t.road as usize]);
        let mut best: BTreeMap<NodeId, (f32, u32)> = BTreeMap::new();
        let mut open = BinaryHeap::new();
        let first = cost(f.road);
        for (n, head) in [(rf.a, f.along), (rf.b, rf.length - f.along)] {
            best.insert(n, (head * first, NOWHERE));
            open.push(Near(head * first, n));
        }
        let last = cost(t.road);
        let tail = |n: NodeId| {
            let a = (n == rt.a).then_some(t.along * last);
            let b = (n == rt.b).then_some((rt.length - t.along) * last);
            a.into_iter().chain(b).fold(f32::INFINITY, f32::min)
        };
        let mut goal: Option<(f32, NodeId)> = None;
        while let Some(Near(c, n)) = open.pop() {
            if goal.is_some_and(|g| g.0 <= c) {
                break;
            }
            if c > best[&n].0 {
                continue;
            }
            let whole = c + tail(n);
            if whole.is_finite() && goal.is_none_or(|g| whole < g.0) {
                goal = Some((whole, n));
            }
            for &r in &self.joins[n as usize] {
                if r == f.road || r == t.road {
                    continue;
                }
                let next = self.far_end(r, n);
                let c = c + self.roads[r as usize].length * cost(r);
                if best.get(&next).is_none_or(|b| c < b.0) {
                    best.insert(next, (c, r));
                    open.push(Near(c, next));
                }
            }
        }
        let Some((_, end)) = goal else {
            return Vec::new();
        };
        let mut legs = vec![Leg {
            road: t.road,
            s0: if end == rt.a { 0.0 } else { rt.length },
            s1: t.along,
        }];
        let mut n = end;
        while let Some(&(_, r)) = best.get(&n).filter(|b| b.1 != NOWHERE) {
            let road = self.roads[r as usize];
            let (s0, s1) = if road.b == n {
                (0.0, road.length)
            } else {
                (road.length, 0.0)
            };
            legs.push(Leg { road: r, s0, s1 });
            n = self.far_end(r, n);
        }
        legs.push(Leg {
            road: f.road,
            s0: f.along,
            s1: if n == rf.a { 0.0 } else { rf.length },
        });
        legs.reverse();
        legs
    }

    /// The way by road from one place to another. Empty when there is none.
    pub fn route(&mut self, from: PlaceId, to: PlaceId) -> Vec<Leg> {
        let (f, t) = (&self.places[from as usize], &self.places[to as usize]);
        self.route_along((f.road, f.along), (t.road, t.along))
    }

    /// Finds the shortest non-doubling `(total, goal, enter, start, leave, hops)`
    /// between two positions on different roads with zero heap allocation and exact
    /// branch-and-bound pruning.
    #[inline]
    fn best_route(
        &mut self,
        from: (u32, f32),
        to: (u32, f32),
    ) -> Option<(f32, NodeId, f32, NodeId, f32, usize)> {
        let (rf, rt) = (self.roads[from.0 as usize], self.roads[to.0 as usize]);
        let mut best: Option<(f32, NodeId, f32, NodeId, f32, usize)> = None;
        let mut best_total = f32::INFINITY;
        for (goal, enter, tail) in [(rt.a, 0.0, to.1), (rt.b, rt.length, rt.length - to.1)] {
            if self.ways[goal as usize].is_none() {
                self.ensure_way(goal);
            }
            let way: &[u32] = self.ways[goal as usize].as_deref().unwrap_or(&[]);
            let roads = self.roads.as_slice();
            for (start, leave, head) in [(rf.a, 0.0, from.1), (rf.b, rf.length, rf.length - from.1)]
            {
                let mut total = head + tail;
                if total >= best_total {
                    continue;
                }
                let mut prev = from.0;
                let mut n = start;
                let mut hops = 0usize;
                while n != goal {
                    let r = way[n as usize];
                    if r == NOWHERE || r == prev {
                        break;
                    }
                    let road = roads[r as usize];
                    total += road.length;
                    if total >= best_total {
                        break;
                    }
                    prev = r;
                    hops += 1;
                    n = if road.a == n { road.b } else { road.a };
                }
                if n != goal || to.0 == prev {
                    continue;
                }
                if total.is_finite() && total < best_total {
                    best_total = total;
                    best = Some((total, goal, enter, start, leave, hops));
                }
            }
        }
        best
    }

    /// Shortest road distance between two places without allocating `Vec<Leg>`.
    pub(crate) fn route_dist(&mut self, from: PlaceId, to: PlaceId) -> f32 {
        let (f, t) = (&self.places[from as usize], &self.places[to as usize]);
        let (from, to) = ((f.road, f.along), (t.road, t.along));
        if from.0 == to.0 {
            return (to.1 - from.1).abs();
        }
        self.best_route(from, to).map_or(0.0, |b| b.0)
    }

    pub fn route_along(&mut self, from: (u32, f32), to: (u32, f32)) -> Vec<Leg> {
        if from.0 == to.0 {
            return vec![Leg {
                road: from.0,
                s0: from.1,
                s1: to.1,
            }];
        }
        let Some((_, goal, enter, start, leave, hops)) = self.best_route(from, to) else {
            return Vec::new();
        };
        let way: &[u32] = self.ways[goal as usize].as_deref().unwrap_or(&[]);
        let roads = self.roads.as_slice();
        let mut legs = Vec::with_capacity(hops + 2);
        legs.push(Leg {
            road: from.0,
            s0: from.1,
            s1: leave,
        });
        let mut n = start;
        while n != goal {
            let r = way[n as usize];
            let road = roads[r as usize];
            legs.push(if road.a == n {
                Leg {
                    road: r,
                    s0: 0.0,
                    s1: road.length,
                }
            } else {
                Leg {
                    road: r,
                    s0: road.length,
                    s1: 0.0,
                }
            });
            n = if road.a == n { road.b } else { road.a };
        }
        legs.push(Leg {
            road: to.0,
            s0: enter,
            s1: to.1,
        });
        legs
    }

    /// Roads that the straight line from `a` to `b` crosses, and where (m along the road).
    pub fn crossings(&self, town: u16, a: Vec2, b: Vec2) -> Vec<(u32, f32)> {
        let mut found = Vec::new();
        let range = self.towns[town as usize].places.clone();
        let (mut low, mut high) = (u32::MAX, 0);
        for p in range {
            low = low.min(self.places[p as usize].road);
            high = high.max(self.places[p as usize].road);
        }
        for r in low..=high {
            let road = self.roads[r as usize];
            let (p, q) = (self.nodes[road.a as usize], self.nodes[road.b as usize]);
            let (d, e) = (b - a, q - p);
            let den = d.perp_dot(e);
            if den.abs() < 1e-3 {
                continue;
            }
            let t = (p - a).perp_dot(e) / den;
            let u = (p - a).perp_dot(d) / den;
            if (0.0..1.0).contains(&t) && (0.0..1.0).contains(&u) {
                found.push((r, u * road.length));
            }
        }
        found
    }
}

enum InTown<'a> {
    Slice(std::iter::Copied<std::slice::Iter<'a, PlaceId>>),
    Scan {
        places: &'a [Place],
        range: std::ops::Range<PlaceId>,
        kind: PlaceKind,
    },
}

impl Iterator for InTown<'_> {
    type Item = PlaceId;

    #[inline]
    fn next(&mut self) -> Option<PlaceId> {
        match self {
            Self::Slice(it) => it.next(),
            Self::Scan {
                places,
                range,
                kind,
            } => range.find(|&p| places[p as usize].kind == *kind),
        }
    }
}

#[derive(PartialEq)]
struct Near(f32, NodeId);
impl Eq for Near {}
impl PartialOrd for Near {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Near {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        o.0.total_cmp(&self.0).then(o.1.cmp(&self.1))
    }
}
