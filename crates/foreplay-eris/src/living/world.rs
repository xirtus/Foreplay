//! The world itself: the clock, the alarms, journeys, money and arrivals.

use crate::brain::{Brain, End};
use crate::inner::Habits;
use crate::living::body::Brawl;
use crate::living::circles::{Circle, Mayor, Race, Values};
use crate::living::city::{Household, View};
use crate::living::danger;
use crate::living::estate::Estate;
use crate::living::land::{Land, Leg, NodeId, PlaceId, PlaceKind, Road};
use crate::living::life::*;
use crate::living::love::{Funeral, Heart, Kid};
use crate::living::market::Market;
use crate::living::minds::{self, GLANCE, can_glance};
use crate::living::nature::Season;
use crate::living::player::Asked;
use crate::living::rng::Rng;
use crate::living::spaces::Project;
use crate::living::story::{Chronicle, Event, EventId, What};
use crate::living::street::Street;
use crate::living::stuff::{Pile, Spot};
use crate::living::ways::{Part, Party};
use crate::living::web::Web;
use bevy_math::Vec2;
use serde::{Deserialize, Serialize};
use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap};
use std::sync::Arc;
use std::time::Instant;

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct AdvProfile {
    pub hourly_ns: u64,
    pub settle_ns: u64,
    pub love_ns: u64,
    pub inner_ns: u64,
    pub ways_ns: u64,
    pub stuff_ns: u64,
    pub danger_ns: u64,
    pub wakes: u64,
    pub decisions: u64,
    pub feel_ns: u64,
    pub weigh_ns: u64,
    pub decide_ns: u64,
    pub set_off_ns: u64,
    pub arrive_ns: u64,
    pub walked_ns: u64,
    pub passes_ns: u64,
    pub steps_ns: u64,
    pub begin_ns: u64,
    pub finish_p_ns: u64,
    pub learn_ns: u64,
    pub animal_ns: u64,
    pub animal_dec: u64,
    pub stale_alarms: u64,
    pub meet_calls: u64,
    pub meets: u64,
    pub meet_collect_ns: u64,
    pub meet_ties_ns: u64,
    pub meet_gossip_ns: u64,
    pub meet_social_ns: u64,
    pub meet_court_ns: u64,
    pub meet_help_ns: u64,
    pub tie_evicts: u64,
    pub gossip_told: u64,
    pub gossip_learned: u64,
}

impl AdvProfile {
    pub(crate) fn add(&mut self, o: Self) {
        self.hourly_ns += o.hourly_ns;
        self.settle_ns += o.settle_ns;
        self.love_ns += o.love_ns;
        self.inner_ns += o.inner_ns;
        self.ways_ns += o.ways_ns;
        self.stuff_ns += o.stuff_ns;
        self.danger_ns += o.danger_ns;
        self.wakes += o.wakes;
        self.decisions += o.decisions;
        self.feel_ns += o.feel_ns;
        self.weigh_ns += o.weigh_ns;
        self.decide_ns += o.decide_ns;
        self.set_off_ns += o.set_off_ns;
        self.arrive_ns += o.arrive_ns;
        self.walked_ns += o.walked_ns;
        self.passes_ns += o.passes_ns;
        self.steps_ns += o.steps_ns;
        self.begin_ns += o.begin_ns;
        self.finish_p_ns += o.finish_p_ns;
        self.learn_ns += o.learn_ns;
        self.animal_ns += o.animal_ns;
        self.animal_dec += o.animal_dec;
        self.stale_alarms += o.stale_alarms;
        self.meet_calls += o.meet_calls;
        self.meets += o.meets;
        self.meet_collect_ns += o.meet_collect_ns;
        self.meet_ties_ns += o.meet_ties_ns;
        self.meet_gossip_ns += o.meet_gossip_ns;
        self.meet_social_ns += o.meet_social_ns;
        self.meet_court_ns += o.meet_court_ns;
        self.meet_help_ns += o.meet_help_ns;
        self.tie_evicts += o.tie_evicts;
        self.gossip_told += o.gossip_told;
        self.gossip_learned += o.gossip_learned;
    }
}

const ROUTE_NOWHERE: u32 = u32::MAX;

#[derive(PartialEq)]
struct RouteNear(f32, NodeId);
impl Eq for RouteNear {}
impl PartialOrd for RouteNear {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for RouteNear {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        o.0.total_cmp(&self.0).then(o.1.cmp(&self.1))
    }
}

/// Immutable, `Arc`-shareable shortest-path routing table mirroring `Land::ways`.
/// Precomputes per-`(goal, start)` path length, hop count, and final incoming
/// road so 4-corner route selection resolves in O(1) whenever a unique winner
/// beats alternatives by > 1 cm, falling back to the exact hop walk on near-ties.
#[derive(Debug)]
pub(crate) struct RouteTable {
    nodes_len: usize,
    roads_len: usize,
    roads_hash: u64,
    total_road_len: f32,
    ways: Vec<Box<[u32]>>,
    dist_tbl: Box<[f32]>,
    last_road: Box<[u32]>,
    hops_tbl: Box<[u16]>,
}

impl RouteTable {
    pub(crate) fn roads_signature(land: &Land) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for r in &land.roads {
            for v in [r.a, r.b, r.length.to_bits(), r.limit.to_bits()] {
                h ^= u64::from(v);
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        h
    }

    pub(crate) fn from_land(land: &Land) -> Option<Self> {
        let n_nodes = land.nodes.len();
        if n_nodes == 0 || n_nodes > 256 || land.roads.is_empty() || land.joins.len() != n_nodes {
            return None;
        }
        let mut ways = Vec::with_capacity(n_nodes);
        let mut best = vec![f32::INFINITY; n_nodes];
        let mut open = BinaryHeap::new();
        for to in 0..n_nodes as NodeId {
            best.fill(f32::INFINITY);
            let mut take = vec![ROUTE_NOWHERE; n_nodes];
            open.clear();
            best[to as usize] = 0.0;
            open.push(RouteNear(0.0, to));
            while let Some(RouteNear(t, n)) = open.pop() {
                if t > best[n as usize] {
                    continue;
                }
                for &r in &land.joins[n as usize] {
                    let road = land.roads[r as usize];
                    let next = if road.a == n { road.b } else { road.a };
                    let t = t + road.length / road.limit + 4.0;
                    if t < best[next as usize] {
                        best[next as usize] = t;
                        take[next as usize] = r;
                        open.push(RouteNear(t, next));
                    }
                }
            }
            ways.push(take.into_boxed_slice());
        }
        let total_pairs = n_nodes * n_nodes;
        let mut dist_tbl = vec![f32::INFINITY; total_pairs].into_boxed_slice();
        let mut last_road = vec![ROUTE_NOWHERE; total_pairs].into_boxed_slice();
        let mut hops_tbl = vec![0u16; total_pairs].into_boxed_slice();
        let roads = land.roads.as_slice();
        for goal in 0..n_nodes {
            let way: &[u32] = &ways[goal];
            let row = goal * n_nodes;
            for start in 0..n_nodes {
                if start == goal {
                    dist_tbl[row + start] = 0.0;
                    last_road[row + start] = ROUTE_NOWHERE;
                    hops_tbl[row + start] = 0;
                    continue;
                }
                let mut n = start as NodeId;
                let mut prev = ROUTE_NOWHERE;
                let mut sum = 0.0f32;
                let mut hops = 0u16;
                while n != goal as NodeId {
                    let r = way[n as usize];
                    if r == ROUTE_NOWHERE || r == prev || hops as usize >= n_nodes {
                        break;
                    }
                    let road = roads[r as usize];
                    sum += road.length;
                    prev = r;
                    hops += 1;
                    n = if road.a == n { road.b } else { road.a };
                }
                if n == goal as NodeId {
                    dist_tbl[row + start] = sum;
                    last_road[row + start] = prev;
                    hops_tbl[row + start] = hops;
                }
            }
        }
        let mut total_road_len = 0.0f32;
        for r in roads {
            total_road_len += r.length;
        }
        Some(Self {
            nodes_len: n_nodes,
            roads_len: land.roads.len(),
            roads_hash: Self::roads_signature(land),
            total_road_len,
            ways,
            dist_tbl,
            last_road,
            hops_tbl,
        })
    }

    #[inline]
    pub(crate) fn total_road_len(&self) -> f32 {
        self.total_road_len
    }

    #[inline]
    pub(crate) fn matches(&self, land: &Land) -> bool {
        self.nodes_len == land.nodes.len() && self.roads_len == land.roads.len()
    }

    #[inline]
    pub(crate) fn matches_exact(&self, land: &Land) -> bool {
        self.matches(land) && self.roads_hash == Self::roads_signature(land)
    }

    #[inline]
    fn best_route_exact(
        &self,
        roads: &[Road],
        from: (u32, f32),
        to: (u32, f32),
    ) -> Option<(f32, NodeId, f32, NodeId, f32, usize)> {
        let (rf, rt) = (roads[from.0 as usize], roads[to.0 as usize]);
        let mut best: Option<(f32, NodeId, f32, NodeId, f32, usize)> = None;
        let mut best_total = f32::INFINITY;
        for (goal, enter, tail) in [(rt.a, 0.0, to.1), (rt.b, rt.length, rt.length - to.1)] {
            let way: &[u32] = &self.ways[goal as usize];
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
                    if r == ROUTE_NOWHERE || r == prev {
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

    #[inline]
    fn best_route(
        &self,
        roads: &[Road],
        from: (u32, f32),
        to: (u32, f32),
    ) -> Option<(f32, NodeId, f32, NodeId, f32, usize)> {
        let (rf, rt) = (roads[from.0 as usize], roads[to.0 as usize]);
        let n_nodes = self.nodes_len;
        let mut best_est = f32::INFINITY;
        let mut second_est = f32::INFINITY;
        let mut max_hops = 0usize;
        let mut best_c: Option<(f32, NodeId, f32, NodeId, f32, usize)> = None;

        for (goal, enter, tail) in [(rt.a, 0.0, to.1), (rt.b, rt.length, rt.length - to.1)] {
            let g = goal as usize;
            let row = g * n_nodes;
            let way: &[u32] = &self.ways[g];
            for (start, leave, head) in [(rf.a, 0.0, from.1), (rf.b, rf.length, rf.length - from.1)]
            {
                let s = start as usize;
                let idx = row + s;
                let mid = self.dist_tbl[idx];
                if !mid.is_finite() {
                    continue;
                }
                if start != goal && (way[s] == from.0 || self.last_road[idx] == to.0) {
                    continue;
                }
                let hops = usize::from(self.hops_tbl[idx]);
                max_hops = max_hops.max(hops);
                let est = (head + tail) + mid;
                if est < best_est {
                    second_est = best_est;
                    best_est = est;
                    best_c = Some((est, goal, enter, start, leave, hops));
                } else if est < second_est {
                    second_est = est;
                }
            }
        }
        let best = best_c?;
        let tie_eps = (best_est * (max_hops.max(1) as f32) * f32::EPSILON * 2.0).max(1e-2);
        if second_est > best_est + tie_eps {
            return Some(best);
        }
        self.best_route_exact(roads, from, to)
    }

    #[inline]
    pub(crate) fn route_dist(&self, land: &Land, from: PlaceId, to: PlaceId) -> f32 {
        let (f, t) = (&land.places[from as usize], &land.places[to as usize]);
        let (from, to) = ((f.road, f.along), (t.road, t.along));
        if from.0 == to.0 {
            return (to.1 - from.1).abs();
        }
        self.best_route_exact(&land.roads, from, to).map_or(0.0, |b| b.0)
    }

    #[inline]
    pub(crate) fn route_into(&self, land: &Land, from: PlaceId, to: PlaceId, out: &mut Vec<Leg>) {
        out.clear();
        let (f, t) = (&land.places[from as usize], &land.places[to as usize]);
        let (from, to) = ((f.road, f.along), (t.road, t.along));
        if from.0 == to.0 {
            out.push(Leg {
                road: from.0,
                s0: from.1,
                s1: to.1,
            });
            return;
        }
        let Some((_, goal, enter, start, leave, hops)) = self.best_route(&land.roads, from, to)
        else {
            return;
        };
        let way: &[u32] = &self.ways[goal as usize];
        let roads = land.roads.as_slice();
        let need = hops + 2;
        out.reserve(need);
        out.push(Leg {
            road: from.0,
            s0: from.1,
            s1: leave,
        });
        let mut n = start;
        while n != goal {
            let r = way[n as usize];
            let road = roads[r as usize];
            out.push(if road.a == n {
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
        out.push(Leg {
            road: to.0,
            s0: enter,
            s1: to.1,
        });
    }
}

/// Where money can be. It only ever moves from one purse to another.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Purse {
    Person(Id),
    Firm(u32),
    Town(u16),
    /// The rest of the country: buys what the mill makes, sells what the shops stock.
    Outside,
}

/// What a game may tune.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Rules {
    /// Game seconds that pass in one second of real movement. 1 is real life; a
    /// game with a one-hour day uses 24, so a walk takes a fitting part of the day.
    pub pace: f32,
    /// How much more often than in real life things go wrong on the road.
    pub mishaps: f32,
    /// Days that every small event is kept. After that only what mattered, or what
    /// somebody still remembers, stays in the book: see [`World::forget`]. `None`
    /// keeps everything, for tests and for reading whole stories.
    pub keeps: Option<Time>,
    /// No animals wander in from beyond the hills and none are born: the game brings
    /// in newcomers itself, for a place where every animal has a body to be seen.
    pub closed: bool,
    /// How much of life goes on out of doors: 0 is usual, 1 a warm town where people eat, sit
    /// and talk on the square.
    pub outdoors: f32,
    /// A machine can take a whole arm. Without this it breaks it; a finger can always go.
    pub lost_limbs: bool,
}

impl Default for Rules {
    fn default() -> Self {
        Self {
            pace: 1.0,
            mishaps: 1.0,
            keeps: None,
            closed: false,
            outdoors: 0.0,
            lost_limbs: false,
        }
    }
}

/// Counters for tests and tuning.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct Tally {
    pub decisions: u64,
    pub meals: u64,
    pub drinks: u64,
    pub trips: u64,
}

#[derive(Clone, Debug)]
pub struct World {
    pub land: Land,
    pub now: Time,
    pub rules: Rules,
    pub beings: Vec<Being>,
    pub folk: Vec<Person>,
    pub firms: Vec<Firm>,
    pub jobs: Vec<Job>,
    pub cases: Vec<Case>,
    /// Children at home, and those who have grown up.
    pub kids: Vec<Kid>,
    pub funerals: Vec<Funeral>,
    pub parties: Vec<Party>,
    /// Clubs, faiths, guilds and gangs, also those that are over.
    pub circles: Vec<Circle>,
    /// By town.
    pub races: Vec<Option<Race>>,
    pub mayors: Vec<Option<Mayor>>,
    /// Who comes along with the player, and until when.
    pub(crate) along: Option<(Id, Time)>,
    pub projects: Vec<Project>,
    /// The one person whose mind is the player's.
    pub player: Option<Id>,
    /// What somebody wants to know of the player.
    pub asked: Option<Asked>,
    /// What the street makes of the player, and what the police know of them.
    pub(crate) encounters: crate::living::encounter::Encounters,
    /// For each place, the building and who owns it.
    pub estates: Vec<Option<Estate>>,
    pub(crate) seed: u64,
    pub carcasses: Vec<Carcass>,
    /// What the streets have seen lately, by road.
    pub streets: BTreeMap<u32, danger::Street>,
    /// Who waits for somebody to rob.
    pub(crate) lurking: Vec<Id>,
    /// Who has been walking whom home, and since when.
    pub(crate) escorts: BTreeMap<(Id, Id), Time>,
    /// Whom the game shows: see [`crate::living::body`].
    pub(crate) bodied: Vec<Id>,
    pub(crate) brawls: Vec<Brawl>,
    /// The other quarters, when this is one of a city, and who leaves for them.
    pub city: Option<View>,
    pub(crate) leaving: Vec<Household>,
    /// What lies on the ground, by where.
    pub lying: BTreeMap<Spot, Vec<Pile>>,
    pub book: Chronicle,
    pub town_cash: Vec<i64>,
    /// Money that went to the rest of the country, less what came from it.
    pub outside: i64,
    pub street: Street,
    pub tally: Tally,
    /// Drivers on the road now, by town.
    pub(crate) driving: Vec<Vec<Id>>,
    pub markets: Vec<Market>,
    pub(crate) hens: Vec<u32>,
    /// Animals alive, by town and kind.
    pub(crate) wild: Vec<[u32; Species::ALL.len()]>,
    /// How many of each kind the country round a town carries. At first as in
    /// [`Nature::start`]; [`World::inhabit`] sets it from a web.
    pub(crate) carries: Vec<[u32; Species::ALL.len()]>,
    /// Derived live indices (rebuilt on unfold; zero bytes in `Fold`/`pack`).
    pub(crate) people: Vec<Id>,
    pub(crate) travelling: Vec<Id>,
    /// Conservative guard: true while any alive being may have `on` or `dose`.
    pub(crate) has_stuff: bool,
    /// Reused scratch arena for `weigh_person` / `decide_arena` (zero bytes in `Fold`/`pack`).
    pub(crate) offers: crate::living::mind::OfferArena,
    /// Reused scratch list for `meet_people` (zero bytes in `Fold`/`pack`).
    pub(crate) meet_buf: Vec<Id>,
    /// Reused `Vec<Leg>` buffers recycled across trip lifecycles (zero bytes in `Fold`/`pack`).
    pub(crate) leg_pool: Vec<Vec<Leg>>,
    /// Reused `Vec<Why>` buffers recycled across trip lifecycles (zero bytes in `Fold`/`pack`).
    pub(crate) why_pool: Vec<Vec<Why>>,
    /// Optional shared precomputed Dijkstra routing table (zero bytes in `Fold`/`pack`).
    pub(crate) route_table: Option<Arc<RouteTable>>,
    /// Optional O(1) phase timing wheel, rumor board, and SoA feel buffer (zero bytes in `Fold`/`pack`).
    pub(crate) phase_wheel: Option<crate::living::wheel::PhaseWheel>,
    /// Intra-bucket wakes when `phase_wheel` is active (min-heap; zero bytes in `Fold`/`pack`).
    pub(crate) wheel_due: BinaryHeap<Reverse<(Time, u32, Id)>>,
    wheel_raw_buf: Vec<crate::living::wheel::DueWake>,
    pub(crate) rumor_board: Option<crate::living::rumor::CityRumorBoard>,
    pub(crate) patron_rumors: Vec<crate::living::rumor::PatronRumorState>,
    pub(crate) rumor_ring_replace: bool,
    pub(crate) routine_macros: bool,
    pub(crate) far_wildlife_lod: bool,
    pub(crate) rumor_seed_posts: u64,
    pub(crate) rumor_note_posts: u64,
    pub(crate) rumor_learned: u64,
    pub(crate) feel_soa: Option<crate::living::batch::CitizenFeelSoa>,
    /// Zero-allocation dirty-venue CSR meeting batcher (zero bytes in `Fold`/`pack`).
    pub(crate) venue_csr: crate::living::batch::DirtyVenueCsr,
    /// Opt-in flag routing ambient venue meetings through [`crate::living::batch::DirtyVenueCsr`].
    pub venue_csr_meet: bool,
    pub(crate) venue_csr_seeded: bool,
    pub(crate) venue_csr_of: Vec<u32>,
    pub(crate) venue_csr_pairs: Vec<(PlaceId, Id, Id)>,
    pub(crate) venue_csr_stats: crate::living::batch::MeetBatchStats,
    pub(crate) prof_on: bool,
    pub(crate) adv_prof: AdvProfile,
    pub(crate) rng: Rng,
    pub(crate) alarms: BinaryHeap<Reverse<(Time, u32, Id)>>,
    pub(crate) next_hour: Time,
    /// Part of a second not yet lived through.
    pub(crate) rest: f32,
}

pub(crate) const FIRST: [&str; 48] = [
    "Rosa", "Milo", "Ines", "Dov", "June", "Tariq", "Bea", "Otto", "Lena", "Cass", "Hugo", "Priya",
    "Sol", "Wanda", "Emil", "Noor", "Gus", "Thea", "Ravi", "Pearl", "Ivo", "Mara", "Abel", "Dina",
    "Felix", "Oona", "Kofi", "Greta", "Leo", "Suki", "Amos", "Vera", "Nils", "Zadie", "Enzo",
    "Faye", "Omar", "Hattie", "Juno", "Paolo", "Edda", "Rufus", "Mina", "Teo", "Agnes", "Luz",
    "Boris", "Celia",
];
pub(crate) const LAST: [&str; 40] = [
    "Quill",
    "Marsh",
    "Okoro",
    "Vance",
    "Pell",
    "Ruiz",
    "Hart",
    "Lindqvist",
    "Bell",
    "Novak",
    "Shah",
    "Crane",
    "Moss",
    "Tanaka",
    "Reyes",
    "Frost",
    "Adeyemi",
    "Locke",
    "Byrne",
    "Silva",
    "Kerr",
    "Dunn",
    "Haddad",
    "Wolfe",
    "Petrov",
    "Lamb",
    "Osei",
    "Grady",
    "Voss",
    "Nakata",
    "Fenn",
    "Castillo",
    "Boone",
    "Yilmaz",
    "Archer",
    "Doyle",
    "Sato",
    "Finch",
    "Mbeki",
    "Rowe",
];

impl World {
    /// One town of about seventy people and ninety animals.
    pub fn small(seed: u64) -> Self {
        Self::county(seed, 1, 42)
    }

    pub fn county(seed: u64, towns: usize, homes: usize) -> Self {
        let mut w = Self::empty(Land::grow(seed, towns, homes), seed);
        for t in 0..towns as u16 {
            w.found(t);
        }
        w
    }

    /// A world on a game's own land with nobody in it yet.
    pub fn empty(land: Land, seed: u64) -> Self {
        let towns = land.towns.len();
        Self {
            land,
            now: 0,
            rules: Rules::default(),
            beings: Vec::new(),
            folk: Vec::new(),
            firms: Vec::new(),
            jobs: Vec::new(),
            cases: Vec::new(),
            kids: Vec::new(),
            funerals: Vec::new(),
            parties: Vec::new(),
            circles: Vec::new(),
            races: vec![None; towns],
            mayors: vec![None; towns],
            along: None,
            projects: Vec::new(),
            player: None,
            asked: None,
            encounters: Default::default(),
            estates: Vec::new(),
            seed,
            carcasses: Vec::new(),
            streets: BTreeMap::new(),
            lurking: Vec::new(),
            escorts: BTreeMap::new(),
            bodied: Vec::new(),
            brawls: Vec::new(),
            city: None,
            leaving: Vec::new(),
            lying: BTreeMap::new(),
            book: Chronicle::default(),
            town_cash: vec![6_000_000; towns],
            outside: 0,
            street: Street::default(),
            tally: Tally::default(),
            driving: vec![Vec::new(); towns],
            markets: vec![Market::new(1); towns],
            hens: vec![24; towns],
            wild: vec![[0; Species::ALL.len()]; towns],
            carries: vec![Species::ALL.map(|s| s.nature().start as u32); towns],
            people: Vec::new(),
            travelling: Vec::new(),
            has_stuff: false,
            offers: crate::living::mind::OfferArena::default(),
            meet_buf: Vec::new(),
            leg_pool: Vec::new(),
            why_pool: Vec::new(),
            route_table: None,
            phase_wheel: None,
            wheel_due: BinaryHeap::new(),
            wheel_raw_buf: Vec::new(),
            rumor_board: None,
            patron_rumors: Vec::new(),
            rumor_ring_replace: false,
            routine_macros: false,
            far_wildlife_lod: false,
            rumor_seed_posts: 0,
            rumor_note_posts: 0,
            rumor_learned: 0,
            feel_soa: None,
            venue_csr: crate::living::batch::DirtyVenueCsr::with_capacity(0, 0),
            venue_csr_meet: false,
            venue_csr_seeded: false,
            venue_csr_of: Vec::new(),
            venue_csr_pairs: Vec::new(),
            venue_csr_stats: crate::living::batch::MeetBatchStats::default(),
            prof_on: false,
            adv_prof: AdvProfile::default(),
            rng: Rng::new(seed),
            alarms: BinaryHeap::new(),
            next_hour: HOUR,
            rest: 0.0,
        }
    }

    /// Opens the shops of a town, fills its homes and its country.
    pub fn found(&mut self, town: u16) {
        use Trade::*;
        let mut homes: Vec<PlaceId> = self.land.in_town(town, PlaceKind::Home).collect();
        let people = homes.len() * 5 / 3;
        // The houses round the college are let to students, room by room.
        let mut study = Vec::new();
        if let Some(c) = self.land.in_town(town, PlaceKind::College).next() {
            let at = |p: PlaceId| self.land.places[p as usize].pos;
            let far = |p: PlaceId| at(p).distance_squared(at(c));
            homes.sort_by(|&a, &b| far(a).total_cmp(&far(b)).then(a.cmp(&b)));
            study = homes.drain(..homes.len() / 15).collect();
            homes.sort_unstable();
        }
        let places = self.land.towns[town as usize].places.clone();
        for p in places {
            let kind = self.land.places[p as usize].kind;
            // Trade, first hour, length, posts.
            let posts: &[(Trade, u32, u32, u32)] = match kind {
                PlaceKind::Diner if p % 2 == 0 => &[(Cook, 6, 8, 2), (Cook, 14, 8, 2)],
                PlaceKind::Diner => &[(Cook, 11, 8, 2)],
                PlaceKind::Grocery => &[(Clerk, 7, 7, 2), (Clerk, 14, 7, 2)],
                PlaceKind::Office => &[(Desk, 8, 9, 6)],
                PlaceKind::Lab => &[(Researcher, 9, 9, 3)],
                PlaceKind::Hotel => &[(Clerk, 7, 8, 2), (Clerk, 15, 8, 2)],
                PlaceKind::Garage => &[(Mechanic, 8, 9, 2)],
                PlaceKind::Farm => &[(Hand, 6, 8, 6)],
                PlaceKind::Mill => &[(Mill, 7, 8, 15), (Mill, 22, 8, 6)],
                PlaceKind::Bar => &[(Barkeep, 17, 8, 2)],
                PlaceKind::Clinic => &[(Nurse, 7, 9, 1), (Nurse, 15, 9, 1), (Nurse, 22, 9, 1)],
                PlaceKind::Police => &[
                    (Officer, 7, 9, 1),
                    (Officer, 15, 9, 1),
                    (Officer, 21, 10, 1),
                ],
                _ => &[],
            };
            if posts.is_empty() {
                continue;
            }
            let public = matches!(kind, PlaceKind::Clinic | PlaceKind::Police);
            self.firms.push(Firm {
                place: p,
                boss: None,
                cash: if public { 0 } else { 900_000 },
                public,
                shut_until: 0,
                slack_until: 0,
                strike_until: 0,
                raise: 0.0,
            });
            let scale = if kind == PlaceKind::Mill {
                (people as f32 / 70.0).max(1.0)
            } else {
                1.0
            };
            for &(trade, start, hours, n) in posts {
                for i in 0..(n as f32 * scale).round() as u32 {
                    // Two people share the week so the doors stay open.
                    let days = if public {
                        0b111_1111
                    } else if i % 2 == 0 {
                        0b001_1111
                    } else {
                        0b111_1100
                    };
                    self.jobs.push(Job {
                        place: p,
                        trade,
                        start,
                        hours,
                        days,
                        holder: None,
                        settled: 0,
                    });
                }
            }
        }
        let worth = self.land.towns[town as usize].worth;
        for i in 0..people {
            let id = self.person(town, Some(homes[i % homes.len()]));
            let p = self.who_mut(id);
            // Where homes are dear live those who can pay for them.
            let had = p.money;
            p.money = ((had as f32 * worth * worth) as i64).max(2_000);
            self.outside -= self.who(id).money - had;
        }
        // Most posts start filled, by whoever fits best. The rest must look for work.
        let first = self.beings.len() - people;
        for j in 0..self.jobs.len() {
            if self.land.places[self.jobs[j].place as usize].town != town || self.rng.chance(0.5) {
                continue;
            }
            let trade = self.jobs[j].trade;
            let best = (first..self.beings.len())
                .map(|i| i as Id)
                .filter(|&i| self.who(i).job.is_none() && self.who(i).can_work())
                .max_by(|&a, &b| {
                    self.who(a).skill[trade as usize].total_cmp(&self.who(b).skill[trade as usize])
                });
            if let Some(id) = best {
                self.jobs[j].holder = Some(id);
                let p = self.who_mut(id);
                p.job = Some(j as u32);
                p.skill[trade as usize] = p.skill[trade as usize].max(trade.needs() + 0.1);
                let firm = self.firm_at(self.jobs[j].place);
                self.firms[firm].boss.get_or_insert(id);
            }
        }
        self.markets[town as usize] = Market::new(people);
        self.stock(town);
        // Everybody has known a few others for years.
        for i in first..first + people {
            for _ in 0..4 {
                let o = first + self.rng.below(people);
                if o != i {
                    let like = self.rng.range(-0.35, 0.8);
                    let known = self.rng.range(0.3, 0.8);
                    for (a, b) in [(i, o), (o, i)] {
                        let p = self.who_mut(a as Id);
                        let slot = p.tie_mut_idx(b as Id);
                        let t = &mut p.ties[slot];
                        t.like = like;
                        t.known = known;
                        t.friends = like > 0.45;
                        p.update_tie_least(slot);
                    }
                }
            }
        }
        let all: Vec<Id> = (first as Id..(first + people) as Id).collect();
        self.old_loves(&all, self.seed + u64::from(town));
        self.old_faiths(town, &all);
        self.students(town, &study);
        let all: Vec<Id> = (first as Id..self.beings.len() as Id)
            .filter(|&i| self.is_person(i))
            .collect();
        self.deeds(town, &all, self.seed + u64::from(town));
        self.first_pets(first as Id);
    }

    /// Wild country on a game's own map: animals, and nobody else.
    pub fn country(land: Land, seed: u64) -> Self {
        let mut w = Self::empty(land, seed);
        for t in 0..w.land.towns.len() as u16 {
            w.stock(t);
        }
        w
    }

    /// Country on a game's own map with the animals of `web`, as many as `km2` of it
    /// holds. See [`Web::cast`].
    pub fn inhabit(land: Land, web: &Web, km2: f32, seed: u64) -> Self {
        let mut w = Self::empty(land, seed);
        for t in 0..w.land.towns.len() as u16 {
            w.carries[t as usize] = web.cast(km2);
            w.stock(t);
        }
        w
    }

    /// Fills the country round a town with animals.
    fn stock(&mut self, town: u16) {
        let mut wild: Vec<PlaceId> = Vec::new();
        use PlaceKind::*;
        for k in [Woods, Meadow, Ridge, Waterhole, Rocks, Kelp, Deep] {
            wild.extend(self.land.in_town(town, k));
        }
        for s in Species::ALL {
            let n = s.nature();
            let dens: Vec<PlaceId> = wild
                .iter()
                .copied()
                .filter(|&p| self.land.places[p as usize].kind == n.den)
                .collect();
            for i in 0..self.carries(town, s) {
                if let Some(&den) = dens.get(i / n.herd % dens.len().max(1)) {
                    self.animal(s, town, den);
                }
            }
        }
    }

    pub fn person(&mut self, town: u16, home: Option<PlaceId>) -> Id {
        let r = &mut self.rng;
        let nature = Nature5 {
            diligent: r.bell(),
            hot: r.bell(),
            kind: r.bell(),
            honest: (r.bell() * 1.25).min(1.0),
            bold: r.bell(),
            social: r.bell(),
        };
        let mut skill = [0.0; Trade::COUNT];
        for s in &mut skill {
            *s = r.unit() * r.unit() * 0.5;
        }
        skill[r.below(Trade::COUNT)] += r.range(0.2, 0.6);
        let age = 19 + (r.bell() * 48.0) as u32;
        let money = (r.unit() * r.unit() * 160_000.0) as i64;
        let car = if r.chance(0.62) { home } else { None };
        let mut name = format!("{} {}", FIRST[r.below(48)], LAST[r.below(40)]);
        // Two people of one name make a bad story.
        while self.beings.iter().rev().take(400).any(|b| b.name == name) {
            name = format!("{} {}", FIRST[self.rng.below(48)], LAST[self.rng.below(40)]);
        }
        let r = &mut self.rng;
        let p = Person {
            age,
            nature,
            money,
            larder: r.below(6) as u32,
            home,
            skill,
            car,
            lonely: r.unit() * 0.5,
            bored: r.unit() * 0.5,
            wheel: 0.35 + 0.65 * r.bell(),
            pension: age > 57,
            grime: r.unit() * 0.5,
            urge: r.unit() * 0.5,
            ..Person::blank()
        };
        self.outside -= money;
        self.folk.push(p);
        let soul = Soul::Person(self.folk.len() as u32 - 1);
        let at = home
            .or_else(|| self.land.in_town(town, PlaceKind::Chapel).next())
            .unwrap_or(0);
        let id = self.being(name, soul, town, at);
        self.people.push(id);
        let mut r = Rng::new(self.seed ^ (u64::from(id) << 28));
        self.who_mut(id).values = Values::grown(&nature, || r.bell());
        self.who_mut(id).prone = Rng::new(self.seed ^ (u64::from(id) << 24)).bell();
        self.who_mut(id).heart = Heart::grown(self.seed ^ (u64::from(id) << 20));
        id
    }

    pub(crate) fn first_name(&self, r: &mut Rng) -> &'static str {
        FIRST[r.below(FIRST.len())]
    }

    pub fn animal(&mut self, s: Species, town: u16, at: PlaceId) -> Id {
        let id = self.being(s.nature().name.to_string(), Soul::Animal(s), town, at);
        self.wild[town as usize][s as usize] += 1;
        let days = s.nature().litter_days;
        let age = self.rng.unit() * days;
        self.beings[id as usize].bred = self.now;
        // Litters of the first animals are spread over the season.
        self.beings[id as usize].born = (age * DAY as f32) as Time;
        id
    }

    pub(crate) fn being(&mut self, name: String, soul: Soul, town: u16, at: PlaceId) -> Id {
        let id = self.beings.len() as Id;
        let r = &mut self.rng;
        self.beings.push(Being {
            name,
            soul,
            town,
            alive: true,
            born: 0,
            at,
            trip: None,
            act: Act::Idle,
            since: self.now,
            until: self.now,
            why: Vec::new(),
            felt: self.now,
            hunger: r.unit() * 0.5,
            thirst: r.unit() * 0.5,
            tired: r.unit() * 0.3 + 0.4,
            health: 1.0,
            threads: Threads::default(),
            stamp: 0,
            fear: Vec::new(),
            bred: self.now,
            known: Vec::new(),
            bad_hours: Vec::new(),
            owner: None,
            on: Vec::new(),
            dose: None,
            brain: Brain::new(
                Arc::clone(if matches!(soul, Soul::Person(_)) {
                    &minds::town().mind
                } else {
                    &minds::wild().mind
                }),
                id,
            ),
            pressed: 0.0,
        });
        self.land.places[at as usize].here.push(id);
        if matches!(soul, Soul::Person(_)) {
            self.mark_venue_dirty(at);
        }
        let soon = self.now + self.rng.below(20 * 60) as Time;
        self.alarm(id, soon);
        id
    }

    // ---- small lookups ----

    pub fn is_person(&self, id: Id) -> bool {
        matches!(self.beings[id as usize].soul, Soul::Person(_))
    }

    /// The person behind an id. Ask only for people.
    pub fn who(&self, id: Id) -> &Person {
        match self.beings[id as usize].soul {
            Soul::Person(i) => &self.folk[i as usize],
            Soul::Animal(_) => unreachable!("{id} is an animal"),
        }
    }

    pub fn who_mut(&mut self, id: Id) -> &mut Person {
        match self.beings[id as usize].soul {
            Soul::Person(i) => &mut self.folk[i as usize],
            Soul::Animal(_) => unreachable!("{id} is an animal"),
        }
    }

    pub fn kind(&self, place: PlaceId) -> PlaceKind {
        self.land.places[place as usize].kind
    }

    pub(crate) fn firm_at(&self, place: PlaceId) -> usize {
        self.firms.partition_point(|f| f.place < place)
    }

    pub fn firm(&self, place: PlaceId) -> Option<&Firm> {
        self.firms
            .get(self.firm_at(place))
            .filter(|f| f.place == place)
    }

    /// Somebody is behind the counter.
    pub fn open(&self, place: PlaceId) -> bool {
        self.staff(place).is_some() && self.firm(place).is_none_or(|f| f.shut_until <= self.now)
    }

    pub fn staff(&self, place: PlaceId) -> Option<Id> {
        self.land.places[place as usize]
            .here
            .iter()
            .copied()
            .find(|&i| self.beings[i as usize].act == Act::Work)
    }

    pub fn note(
        &mut self,
        what: What,
        who: Id,
        other: Option<Id>,
        place: Option<PlaceId>,
        cause: EventId,
        n: i64,
    ) -> EventId {
        let e = self.book.add(Event {
            when: self.now,
            what,
            who,
            other,
            place,
            cause,
            n,
        });
        self.witness(e);
        let (mine, theirs) = what.felt();
        for (id, feel) in [(Some(who), mine), (other, theirs)] {
            if let Some(id) = id.filter(|&id| feel != 0.0 && self.is_person(id)) {
                self.remember(id, e, feel);
            }
        }
        self.marks_the_place(e);
        if let (Some(pl), Some(board)) = (place, self.rumor_board.as_mut()) {
            let judged = what.judged(who, other);
            let danger_or_key = matches!(
                what,
                What::Flirted
                    | What::Stole
                    | What::Died
                    | What::Mugged
                    | What::FoughtOffMugger
                    | What::Threatened
                    | What::Fought
                    | What::Mauled
                    | What::Scared
                    | What::ShotByMistake
            );
            let postable = if self.rumor_ring_replace {
                judged.is_some()
                    || danger_or_key
                    || ((mine != 0.0 || theirs != 0.0) && what.weight() >= 2.0)
            } else {
                judged.is_some() || danger_or_key || (mine != 0.0 || theirs != 0.0)
            };
            let origin = judged.map_or(who, |(about, _)| about);
            if postable && board.post_event(pl as usize, e, what, origin, self.now as f32) {
                self.rumor_note_posts += 1;
            }
        }
        e
    }

    // ---- money ----

    fn purse(&mut self, p: Purse) -> &mut i64 {
        match p {
            Purse::Person(i) => &mut self.who_mut(i).money,
            Purse::Firm(i) => {
                if self.firms[i as usize].public {
                    let t = self.land.places[self.firms[i as usize].place as usize].town;
                    &mut self.town_cash[t as usize]
                } else {
                    &mut self.firms[i as usize].cash
                }
            }
            Purse::Town(t) => &mut self.town_cash[t as usize],
            Purse::Outside => &mut self.outside,
        }
    }

    /// Moves up to `cents`, never more than is there, and says how much moved.
    pub fn pay(&mut self, from: Purse, to: Purse, cents: i64) -> i64 {
        let there = if from == Purse::Outside {
            cents
        } else {
            (*self.purse(from)).min(cents)
        };
        let moved = there.max(0);
        *self.purse(from) -= moved;
        *self.purse(to) += moved;
        moved
    }

    /// Every cent there is. It never changes.
    pub fn all_money(&self) -> i64 {
        self.folk.iter().map(|p| p.money).sum::<i64>()
            + self.firms.iter().map(|f| f.cash).sum::<i64>()
            + self.town_cash.iter().sum::<i64>()
            + self.outside
    }

    // ---- turbo (phase wheel, rumor ring, SoA feel batch) ----

    /// Activates the O(1) [`PhaseWheel`] scheduler and migrates all live alarms from `self.alarms`.
    pub fn enable_phase_wheel(&mut self) {
        if self.phase_wheel.is_some() {
            return;
        }
        let mut wheel = crate::living::wheel::PhaseWheel::with_config(
            self.beings.len().max(64),
            crate::living::wheel::DEFAULT_WHEEL_SLOTS,
            DAY as f64,
        );
        let mut scratch = Vec::new();
        wheel.advance_to(f64::from(self.now), &mut scratch);
        let wheel_tick = wheel.current_tick();
        let mut seen = vec![false; self.beings.len()];
        let mut due = Vec::new();
        while let Some(Reverse((at, stamp, id))) = self.alarms.pop() {
            let idx = id as usize;
            if let Some(b) = self.beings.get(idx)
                && b.alive
                && b.stamp == stamp
                && !seen[idx]
            {
                seen[idx] = true;
                let at = at.max(self.now);
                let at_s = f64::from(at);
                if wheel.tick_of(at_s) > wheel_tick {
                    wheel.push_wake(id, at_s);
                } else {
                    due.push(Reverse((at, b.stamp, id)));
                }
            }
        }
        self.wheel_due = BinaryHeap::from(due);
        self.phase_wheel = Some(wheel);
    }

    fn init_rumor_board(&mut self) {
        if self.rumor_board.is_some() {
            return;
        }
        let mut board = crate::living::rumor::CityRumorBoard::new(self.land.places.len());
        let cap = self.book.events.len().min(256);
        let mut posts = 0u64;
        for (eid, ev) in self.book.events.numbered().rev().take(cap) {
            if let Some(pl) = ev.place {
                let (m, o) = ev.what.felt();
                let judged = ev.what.judged(ev.who, ev.other);
                let postable = (m != 0.0 || o != 0.0)
                    || judged.is_some()
                    || matches!(
                        ev.what,
                        What::Flirted
                            | What::Stole
                            | What::Died
                            | What::Mugged
                            | What::FoughtOffMugger
                            | What::Threatened
                            | What::Fought
                            | What::Mauled
                            | What::Scared
                            | What::ShotByMistake
                    );
                let origin = judged.map_or(ev.who, |(about, _)| about);
                if postable
                    && board.post_event(pl as usize, eid, ev.what, origin, ev.when as f32)
                {
                    posts += 1;
                }
            }
        }
        self.patron_rumors =
            vec![crate::living::rumor::PatronRumorState::default(); self.beings.len()];
        self.rumor_board = Some(board);
        self.rumor_seed_posts += posts;
    }

    /// Activates the venue-level [`CityRumorBoard`] in replacement mode, substituting
    /// O(1) venue enter/exit ring sampling for O(N) pairwise `gossip()` in `meet()`.
    pub fn enable_rumor_ring(&mut self) {
        self.init_rumor_board();
        if self.rumor_ring_replace {
            return;
        }
        self.rumor_ring_replace = true;
        if self.patron_rumors.len() < self.beings.len() {
            self.patron_rumors.resize(
                self.beings.len(),
                crate::living::rumor::PatronRumorState::default(),
            );
        }
        let now_s = self.now as f32;
        for &id in &self.people {
            let b = &self.beings[id as usize];
            if !b.alive {
                continue;
            }
            let Soul::Person(pi) = b.soul else { continue };
            let state = &mut self.patron_rumors[id as usize];
            for w in &self.folk[pi as usize].hearsay.list {
                let ev = self.book.events[w.event as usize];
                if ev.what != What::Nothing {
                    let slot = crate::living::rumor::RumorSlot::from_event(
                        w.event,
                        ev.what,
                        w.when as f32,
                        w.about,
                    );
                    state.record_learned_at(
                        slot,
                        now_s,
                        crate::living::rumor::DEFAULT_HALF_LIFE_S,
                    );
                }
            }
        }
    }

    /// Enables routine-compiled macro scheduling (`RoutineTemplate8` + `next_need_wake`)
    /// to skip mid-shift/sleep `can_glance` micro-wakes (`FP_ERIS_MACRO=1`).
    pub fn enable_routine_macros(&mut self) {
        self.routine_macros = true;
        self.enable_phase_wheel();
    }

    /// Enables 3-hour `part_of_day` macro-cadence stepping for unwatched far-quarter
    /// animals (`FP_ERIS_FAR_WILDLIFE=1`).
    pub fn enable_far_wildlife_lod(&mut self) {
        self.far_wildlife_lod = true;
    }

    fn seed_venue_csr_if_needed(&mut self) {
        if self.venue_csr_seeded {
            return;
        }
        self.venue_csr.ensure_venues(self.land.places.len());
        self.venue_csr
            .last_met_s
            .resize(self.beings.len(), f32::NEG_INFINITY);
        self.venue_csr.last_met_s.fill(f32::NEG_INFINITY);
        for (idx, b) in self.beings.iter().enumerate() {
            if !b.alive {
                continue;
            }
            let Soul::Person(pi) = b.soul else { continue };
            let mut latest: Time = 0;
            for t in &self.folk[pi as usize].ties {
                if t.met > latest {
                    latest = t.met;
                }
            }
            if latest > 0 {
                self.venue_csr.last_met_s[idx] = latest as f32;
            }
        }
        self.venue_csr_seeded = true;
    }

    #[inline]
    pub(crate) fn is_csr_meet_eligible(&self, id: Id) -> bool {
        let Some(b) = self.beings.get(id as usize) else {
            return false;
        };
        b.alive
            && b.trip.is_none()
            && matches!(b.soul, Soul::Person(_))
            && !self.is_player(id)
            && !matches!(
                b.act,
                Act::Sleep
                    | Act::Burgle
                    | Act::Jail
                    | Act::Heal
                    | Act::Steal
                    | Act::Wash
                    | Act::Toilet
            )
    }

    fn populate_venue_csr_of(&mut self) {
        let places = self.land.places.len();
        let n = self.beings.len();
        self.venue_csr_of.resize(n, u32::MAX);
        self.venue_csr_of.fill(u32::MAX);
        for id in 0..n as Id {
            if self.is_csr_meet_eligible(id) {
                let at = self.beings[id as usize].at;
                if (at as usize) < places {
                    self.venue_csr_of[id as usize] = at;
                }
            }
        }
    }

    fn init_venue_csr(&mut self) {
        if self.venue_csr_seeded {
            self.venue_csr.ensure_venues(self.land.places.len());
            return;
        }
        self.seed_venue_csr_if_needed();
        self.venue_csr.ensure_venues(self.land.places.len());
        self.populate_venue_csr_of();
        self.venue_csr.rebuild_csr(&self.venue_csr_of);
    }

    #[inline]
    pub(crate) fn mark_venue_dirty(&mut self, place: PlaceId) {
        if !self.venue_csr_meet && !self.venue_csr_seeded {
            return;
        }
        if !self.venue_csr_seeded {
            self.init_venue_csr();
        }
        self.venue_csr.ensure_venues(self.land.places.len());
        self.venue_csr.mark_dirty(place as usize);
    }

    /// Activates dirty-venue CSR meeting batching ([`crate::living::batch::DirtyVenueCsr`])
    /// with the exact `6 * HOUR` repeat-meeting cooldown and deterministic bounded pairs.
    pub fn enable_venue_csr_meet(&mut self) {
        self.init_venue_csr();
        self.venue_csr_meet = true;
    }

    /// Whether dirty-venue CSR meeting batching is active.
    pub fn is_venue_csr_meet_enabled(&self) -> bool {
        self.venue_csr_meet
    }

    /// Cumulative [`crate::living::batch::MeetBatchStats`] recorded across
    /// [`Self::dispatch_dirty_venue_meets`] passes.
    pub fn venue_csr_stats(&self) -> crate::living::batch::MeetBatchStats {
        self.venue_csr_stats
    }

    /// Rebuilds the CSR table over currently eligible citizens while preserving
    /// the dirty-venue bitset, dispatches bounded meeting pairs for dirty venues
    /// outside the `6 * HOUR` repeat-meeting cooldown, and runs live
    /// [`World::meet`] evaluations.
    pub fn dispatch_dirty_venue_meets(&mut self) -> crate::living::batch::MeetBatchStats {
        let places = self.land.places.len();
        if places == 0 || self.beings.is_empty() {
            self.venue_csr.ensure_venues(places);
            self.venue_csr.clear_dirty();
            return crate::living::batch::MeetBatchStats::default();
        }
        let just_built = !self.venue_csr_seeded;
        if just_built {
            self.init_venue_csr();
        } else {
            self.venue_csr.ensure_venues(places);
        }
        if !self.venue_csr.has_dirty() {
            return crate::living::batch::MeetBatchStats::default();
        }
        let t_col = self.prof_on.then(Instant::now);
        if !just_built {
            self.populate_venue_csr_of();
            self.venue_csr
                .rebuild_csr_preserving_dirty(&self.venue_csr_of);
        }
        let now_s = self.now as f32;
        let mut pairs = std::mem::take(&mut self.venue_csr_pairs);
        pairs.clear();
        let stats = self.venue_csr.dispatch_dirty_meets_by_venue(
            now_s,
            crate::living::batch::MEET_COOLDOWN_S,
            |venue, a, b| {
                pairs.push((venue as PlaceId, a, b));
            },
        );
        if let Some(t) = t_col {
            self.adv_prof.meet_collect_ns += t.elapsed().as_nanos() as u64;
        }
        self.venue_csr_stats.dirty_venues_visited += stats.dirty_venues_visited;
        self.venue_csr_stats.skipped_small += stats.skipped_small;
        self.venue_csr_stats.skipped_cooldown += stats.skipped_cooldown;
        self.venue_csr_stats.pairs_emitted += stats.pairs_emitted;

        for &(here, a, b) in &pairs {
            if a == b || (here as usize) >= self.land.places.len() {
                continue;
            }
            if !self.is_csr_meet_eligible(a) || !self.is_csr_meet_eligible(b) {
                continue;
            }
            if self.beings[a as usize].at != here || self.beings[b as usize].at != here {
                continue;
            }
            self.own_dice(0xD1A7_C5A1_0000_0000u64 ^ (u64::from(a) << 32) ^ u64::from(b));
            self.meet(a, b, here);
        }
        pairs.clear();
        self.venue_csr_pairs = pairs;
        stats
    }

    /// Enables the [`PhaseWheel`] scheduler, non-lossy [`CityRumorBoard`] tracking,
    /// and non-lossy [`crate::living::batch::DirtyVenueCsr`] dirty-venue tracking.
    pub fn enable_turbo(&mut self) {
        self.enable_phase_wheel();
        self.init_rumor_board();
        self.init_venue_csr();
    }

    /// Whether any turbo accelerator (phase wheel, rumor board, or dirty-venue CSR
    /// meeting batcher) is active.
    pub fn is_turbo(&self) -> bool {
        self.phase_wheel.is_some() || self.rumor_board.is_some() || self.venue_csr_meet
    }

    /// Whether O(1) rumor ring replacement is active (`FP_ERIS_RUMOR=1`).
    pub fn is_rumor_ring_enabled(&self) -> bool {
        self.rumor_ring_replace
    }

    /// Whether routine macro scheduling is active (`FP_ERIS_MACRO=1`).
    pub fn is_routine_macros_enabled(&self) -> bool {
        self.routine_macros
    }

    /// Whether far-quarter wildlife LOD is active (`FP_ERIS_FAR_WILDLIFE=1`).
    pub fn is_far_wildlife_lod_enabled(&self) -> bool {
        self.far_wildlife_lod
    }

    /// Returns `(rumor_posts, rumor_learned)` recorded since the rumor ring was enabled.
    pub fn rumor_stats(&self) -> (u64, u64) {
        (
            self.rumor_seed_posts + self.rumor_note_posts,
            self.rumor_learned,
        )
    }

    /// Projects living citizens' needs into the reusable branchless SoA buffer
    /// for read-only wake-crossing estimation at `self.now` without mutating
    /// citizen needs, cached mood, sleep recovery, starvation state, or `b.felt`.
    /// Only the scratch buffer `self.feel_soa` is updated.
    pub fn sweep_feel_batch(&mut self) -> usize {
        let now = self.now;
        let now_f = f64::from(now);
        let mut soa = self.feel_soa.take().unwrap_or_else(|| {
            crate::living::batch::CitizenFeelSoa::with_capacity(
                self.people.len(),
                crate::living::batch::NeedRates::default(),
            )
        });
        soa.hunger.clear();
        soa.tired.clear();
        soa.lonely.clear();
        soa.bored.clear();
        soa.fear.clear();
        soa.joy.clear();
        soa.mood.clear();
        soa.asleep.clear();
        soa.last_t.clear();
        soa.dirty_mask.clear();

        for &id in &self.people {
            let Some(b) = self.beings.get(id as usize) else {
                continue;
            };
            if !b.alive {
                continue;
            }
            let Soul::Person(pi) = b.soul else {
                continue;
            };
            let asleep = matches!(b.act, Act::Sleep | Act::Rest) && b.trip.is_none();
            let fear = b.fear.iter().map(|f| f.1).fold(0.0f32, f32::max);
            let p = &self.folk[pi as usize];
            let joy = p.memories.mood(now_f).clamp(0.0, 1.0);
            soa.push_with_sleep(
                b.hunger,
                b.tired,
                p.lonely,
                p.bored,
                fear,
                joy,
                b.felt as f32,
                asleep,
            );
        }

        let wakes = soa.sweep_feel_branchless(now as f32);
        self.feel_soa = Some(soa);
        wakes
    }

    // ---- time ----

    pub(crate) fn alarm(&mut self, id: Id, at: Time) {
        let b = &mut self.beings[id as usize];
        b.stamp += 1;
        let at = at.max(self.now);
        if let Some(wheel) = self.phase_wheel.as_mut() {
            let at_s = f64::from(at);
            if wheel.tick_of(at_s) > wheel.current_tick() {
                wheel.push_wake(id, at_s);
            } else {
                // Invalidate any prior queued entry for `id` in the wheel, then schedule
                // the exact immediate or intra-bucket wake in `self.wheel_due` (`self.alarms` stays empty).
                wheel.push_wake(id, f64::INFINITY);
                self.wheel_due.push(Reverse((at, b.stamp, id)));
            }
        } else {
            self.alarms.push(Reverse((at, b.stamp, id)));
        }
    }

    /// Lives through `seconds` of game time.
    pub fn advance(&mut self, seconds: Time) {
        if self.venue_csr_meet && !self.venue_csr_seeded {
            self.init_venue_csr();
        }
        let end = self.now + seconds;
        while self.now < end {
            // With somebody watching, the street moves in between.
            let step = if self.street.watch.is_some() {
                (self.now + 1).min(end)
            } else {
                end
            };
            self.events_until(step);
            if self.street.watch.is_some() {
                self.drive(1.0);
            }
        }
    }

    /// For a game loop: any length of real frame, in game seconds.
    pub fn frame(&mut self, seconds: f32) {
        self.rest += seconds;
        let whole = self.rest.floor();
        self.rest -= whole;
        self.advance(whole as Time);
    }

    /// Follow the cars within `radius` of `centre` for real, or stop.
    pub fn watch(&mut self, spot: Option<(Vec2, f32)>) {
        self.street.watch = spot;
        if spot.is_none() {
            self.release_street();
        }
    }

    fn events_until(&mut self, end: Time) {
        if self.phase_wheel.is_some() {
            loop {
                let next = self.wheel_due.peek().map_or(Time::MAX, |a| a.0.0);
                let limit = self.next_hour.min(end);
                let wheel_now = self.phase_wheel.as_ref().map_or(0.0, |w| w.now_s()) as Time;
                if next > wheel_now && wheel_now < limit {
                    // Advance at most one bucket, and never past the earliest pending
                    // `wheel_due` wake or `limit`, so `wheel.now_s()` stays honest.
                    let next_step = {
                        let w = self.phase_wheel.as_ref().expect("checked is_some");
                        w.current_bucket_end_s().ceil() as Time
                    };
                    let step_to = next_step.max(wheel_now.saturating_add(1)).min(limit).min(next);
                    let mut raw = std::mem::take(&mut self.wheel_raw_buf);
                    raw.clear();
                    if let Some(w) = self.phase_wheel.as_mut() {
                        w.advance_to(f64::from(step_to), &mut raw);
                    }
                    for d in raw.drain(..) {
                        let id = d.agent_id;
                        let Some(b) = self.beings.get(id as usize) else {
                            continue;
                        };
                        if !b.alive {
                            if self.prof_on {
                                self.adv_prof.stale_alarms += 1;
                            }
                            continue;
                        }
                        let at = d.at_s.max(f64::from(self.now)) as Time;
                        self.wheel_due.push(Reverse((at, b.stamp, id)));
                    }
                    self.wheel_raw_buf = raw;
                    continue;
                }
                if self.next_hour <= next.min(end) {
                    self.now = self.next_hour;
                    self.next_hour += HOUR;
                    self.own_dice(u64::from(Id::MAX));
                    self.hourly();
                    continue;
                }
                if next > end {
                    break;
                }
                let Some(Reverse((at, stamp, id))) = self.wheel_due.pop() else {
                    break;
                };
                let b = &self.beings[id as usize];
                if b.stamp != stamp || !b.alive {
                    if self.prof_on {
                        self.adv_prof.stale_alarms += 1;
                    }
                    continue;
                }
                self.now = at;
                self.wake(id);
            }
            self.now = end;
            return;
        }
        loop {
            let next = self.alarms.peek().map_or(Time::MAX, |a| a.0.0);
            if self.next_hour <= next.min(end) {
                self.now = self.next_hour;
                self.next_hour += HOUR;
                self.own_dice(u64::from(Id::MAX));
                self.hourly();
                continue;
            }
            if next > end {
                break;
            }
            let Some(Reverse((at, stamp, id))) = self.alarms.pop() else {
                break;
            };
            let b = &self.beings[id as usize];
            if b.stamp != stamp || !b.alive {
                if self.prof_on {
                    self.adv_prof.stale_alarms += 1;
                }
                continue;
            }
            self.now = at;
            self.wake(id);
        }
        self.now = end;
    }

    /// Every decision has its own dice. So one thing that goes another way changes
    /// what follows from it, and nothing else.
    pub(crate) fn own_dice(&mut self, who: u64) {
        let when = u64::from(self.now).wrapping_mul(0xa24b_aed4_963e_e407);
        self.rng = Rng::new(self.seed ^ when ^ who.wrapping_mul(0x9fb2_1c65_1e98_df25));
    }

    fn wake(&mut self, id: Id) {
        if self.prof_on {
            self.adv_prof.wakes += 1;
        }
        self.own_dice(id.into());
        let t_feel = self.prof_on.then(Instant::now);
        self.feel(id);
        if let Some(t) = t_feel {
            self.adv_prof.feel_ns += t.elapsed().as_nanos() as u64;
        }
        if !self.beings[id as usize].alive || self.holds_for_fight(id) {
            return;
        }
        if let Some(t) = &self.beings[id as usize].trip {
            if t.held {
                return;
            }
            if t.crash {
                self.far_crash(id);
            } else if let Some(last) = self.awaits(id) {
                self.alarm(id, last);
            } else {
                let t_arr = self.prof_on.then(Instant::now);
                self.arrive(id);
                if let Some(t) = t_arr {
                    self.adv_prof.arrive_ns += t.elapsed().as_nanos() as u64;
                }
            }
            return;
        }
        let b = &self.beings[id as usize];
        if self.now < b.until && can_glance(b.act) {
            // Looks up from it: go on, or is something else more pressing?
            // Under `routine_macros`, `start()` skips intermediate glance alarms so any
            // wake arriving before `b.until` came from an explicit interrupt (`time_to_go`).
            if self.is_person(id) {
                self.think_person(id);
            } else {
                let t_an = self.prof_on.then(Instant::now);
                self.think_animal(id);
                if let Some(t) = t_an {
                    self.adv_prof.animal_ns += t.elapsed().as_nanos() as u64;
                }
            }
            return;
        }
        let (before, at, part) = (b.pressed, b.at, Habits::part(hour(b.since)));
        if self.is_person(id) {
            let t_fp = self.prof_on.then(Instant::now);
            self.finish_person(id);
            if let Some(t) = t_fp {
                self.adv_prof.finish_p_ns += t.elapsed().as_nanos() as u64;
            }
            let t_lr = self.prof_on.then(Instant::now);
            self.learn_from(id, before, part, at);
            if let Some(t) = t_lr {
                self.adv_prof.learn_ns += t.elapsed().as_nanos() as u64;
            }
            if self.routine_macros
                && !self.is_player(id)
                && self.beings[id as usize].alive
                && self.beings[id as usize].trip.is_none()
            {
                let cur_at = self.beings[id as usize].at;
                let k = self.kind(cur_at);
                if !k.wild() && k != PlaceKind::Park {
                    let washed_home = {
                        let p = self.who_mut(id);
                        if p.urge > 0.35 {
                            p.urge = 0.0;
                        }
                        if p.home == Some(cur_at) && p.grime > 0.35 {
                            p.grime = 0.0;
                            true
                        } else {
                            false
                        }
                    };
                    if washed_home {
                        self.beings[id as usize].on.clear();
                    }
                }
            }
            if self.beings[id as usize].alive && self.beings[id as usize].trip.is_none() {
                self.think_person(id);
            }
        } else {
            let t_an = self.prof_on.then(Instant::now);
            self.finish_animal(id);
            self.beings[id as usize]
                .brain
                .end(End::Done, f64::from(self.now));
            if self.beings[id as usize].alive && self.beings[id as usize].trip.is_none() {
                self.think_animal(id);
            }
            if let Some(t) = t_an {
                self.adv_prof.animal_ns += t.elapsed().as_nanos() as u64;
            }
        }
    }

    /// Lets the time since the last look act on the body.
    pub fn feel(&mut self, id: Id) {
        let now = self.now;
        let b = &mut self.beings[id as usize];
        let h = (now - b.felt) as f32 / HOUR as f32;
        if h <= 0.0 {
            return;
        }
        b.felt = now;
        let asleep = matches!(b.act, Act::Sleep | Act::Rest) && b.trip.is_none();
        match b.soul {
            Soul::Person(i) => {
                let p = &mut self.folk[i as usize];
                b.hunger += h * if asleep { 1.0 / 40.0 } else { 1.0 / 17.0 };
                b.thirst += h / 10.0;
                b.tired += h * if asleep { -1.0 / 8.5 } else { 1.0 / 18.0 };
                p.lonely = (p.lonely + h * (0.4 + p.nature.social) / 55.0).clamp(0.0, 1.0);
                p.bored =
                    (p.bored + h / if b.act == Act::Work { 60.0 } else { 80.0 }).clamp(0.0, 1.0);
                p.drunk = (p.drunk - h / 7.0).max(0.0);
                let dirty = if b.act == Act::Work { 30.0 } else { 48.0 };
                p.grime = (p.grime + h / dirty).min(1.0);
                p.urge = (p.urge + h / if asleep { 13.0 } else { 6.5 }).min(1.0);
                let mood = p.mood_cached(f64::from(now));
                let load = (b.hunger - 0.6).max(0.0)
                    + (b.tired - 0.8).max(0.0)
                    + 0.35 * p.poor()
                    + if p.heart.cross { 0.12 } else { 0.0 }
                    - 0.5 * mood.min(0.2);
                p.strain.live(load.clamp(0.0, 1.0), p.nature.bold, h);
                if !b.fear.is_empty() {
                    for f in &mut b.fear {
                        f.1 *= 1.0 - (h / 24.0 / danger::FORGETS).min(1.0);
                    }
                    b.fear.retain(|f| f.1 > 0.05);
                }
                // Cannot gate solely on `b.fear.len()` shrinking: `shore.rs:65` records `bad_hours`
                // on a mauling without pushing `fear`, so check `!b.bad_hours.is_empty()` for bit-exactness.
                if !b.bad_hours.is_empty() {
                    let fear = &b.fear;
                    b.bad_hours.retain(|h| fear.iter().any(|f| f.0 == h.0));
                }
                // The town has taps. Only the wild has thirst.
                if b.trip.is_none() {
                    b.thirst = 0.0;
                }
                if matches!(b.act, Act::Heal) {
                    b.health = (b.health + h / 55.0).min(1.0);
                } else if b.hunger > 1.0 {
                    b.health -= h * 0.006;
                } else {
                    b.health = (b.health + h / 400.0).min(1.0);
                }
            }
            Soul::Animal(s) => {
                let n = s.nature();
                // A bear lives on its fat through the winter.
                let winter = s == Species::Bear && Season::at(now) == Season::Winter;
                let slow = match asleep {
                    true if winter => 0.08,
                    true => 0.6,
                    false => 1.0,
                };
                b.hunger += h / n.hunger_hours * slow;
                b.thirst += h / n.thirst_hours * slow;
                b.tired += h * if asleep { -1.0 / 9.0 } else { 1.0 / 14.0 };
                if b.hunger > 1.0 {
                    b.health -= h * 0.012;
                } else if b.thirst > 1.0 {
                    b.health -= h * 0.03;
                } else {
                    b.health = (b.health + h / 200.0).min(1.0);
                }
                for f in &mut b.fear {
                    f.1 *= 1.0 - (h / 60.0).min(1.0);
                }
                b.fear.retain(|f| f.1 > 0.05);
            }
        }
        b.hunger = b.hunger.clamp(0.0, 1.5);
        b.thirst = b.thirst.clamp(0.0, 1.5);
        b.tired = b.tired.clamp(0.0, 1.3);
        if b.health <= 0.0 {
            self.die(id, None, 0);
        }
    }

    // ---- journeys ----

    #[inline]
    pub(crate) fn take_leg_buf(&mut self) -> Vec<Leg> {
        let mut v = self.leg_pool.pop().unwrap_or_default();
        v.clear();
        v
    }

    #[inline]
    pub(crate) fn recycle_leg_buf(&mut self, mut legs: Vec<Leg>) {
        if legs.capacity() > 0 && self.leg_pool.len() < 64 {
            legs.clear();
            self.leg_pool.push(legs);
        }
    }

    #[inline]
    pub(crate) fn take_why_buf(&mut self, slice: &[Why]) -> Vec<Why> {
        let mut v = self.why_pool.pop().unwrap_or_default();
        v.clear();
        v.extend_from_slice(slice);
        v
    }

    #[inline]
    pub(crate) fn recycle_why_buf(&mut self, mut why: Vec<Why>) {
        if why.capacity() > 0 && self.why_pool.len() < 64 {
            why.clear();
            self.why_pool.push(why);
        }
    }

    #[inline]
    pub(crate) fn route_pooled(&mut self, from: PlaceId, to: PlaceId) -> Vec<Leg> {
        let mut out = self.take_leg_buf();
        let (f_road, f_along) = {
            let fp = &self.land.places[from as usize];
            (fp.road, fp.along)
        };
        let (t_road, t_along) = {
            let tp = &self.land.places[to as usize];
            (tp.road, tp.along)
        };
        if f_road == t_road {
            out.push(Leg {
                road: f_road,
                s0: f_along,
                s1: t_along,
            });
            return out;
        }
        if let Some(rt) = &self.route_table {
            if rt.matches_exact(&self.land) {
                rt.route_into(&self.land, from, to, &mut out);
                return out;
            }
            self.route_table = None;
        }
        if self.land.nodes.len() <= 256
            && let Some(rt) = RouteTable::from_land(&self.land)
        {
            rt.route_into(&self.land, from, to, &mut out);
            self.route_table = Some(Arc::new(rt));
            return out;
        }
        self.recycle_leg_buf(out);
        self.land.route(from, to)
    }

    #[inline]
    pub(crate) fn route_dist_fast(&mut self, from: PlaceId, to: PlaceId) -> f32 {
        if let Some(rt) = &self.route_table {
            if rt.matches_exact(&self.land) {
                return rt.route_dist(&self.land, from, to);
            }
            self.route_table = None;
        }
        self.land.route_dist(from, to)
    }

    /// Sets off to do `plan`, or starts at once when already there.
    pub(crate) fn set_off(&mut self, id: Id, plan: Plan) {
        let t_so = self.prof_on.then(Instant::now);
        self.set_off_inner(id, plan);
        if let Some(t) = t_so {
            self.adv_prof.set_off_ns += t.elapsed().as_nanos() as u64;
        }
    }

    fn set_off_inner(&mut self, id: Id, plan: Plan) {
        self.beings[id as usize].why.clone_from(&plan.why);
        let from = self.beings[id as usize].at;
        if plan.place == from {
            let mut plan = plan;
            let why = std::mem::take(&mut plan.why);
            self.recycle_why_buf(why);
            self.begin(id, plan);
            return;
        }
        self.tally.trips += 1;
        let (a, b) = (
            self.land.places[from as usize].pos,
            self.land.places[plan.place as usize].pos,
        );
        let pace = self.rules.pace;
        let mut along = None;
        let (mode, legs, seconds) = if self.is_pet(id) {
            // Cats and dogs use the streets.
            let legs = self.route_pooled(from, plan.place);
            let metres: f32 = legs.iter().map(|l| l.length()).sum();
            (Mode::Walk, legs, metres / self.mass_speed(id))
        } else if let Soul::Animal(s) = self.beings[id as usize].soul {
            (Mode::Wild, Vec::new(), a.distance(b) / s.nature().speed)
        } else {
            let legs = self.route_pooled(from, plan.place);
            let (legs, uneasy) =
                if self.beings[id as usize].fear.is_empty() || plan.why.contains(&Why::Escorts) {
                    (legs, false)
                } else {
                    self.careful_way(id, from, plan.place, legs)
                };
            let metres: f32 = legs.iter().map(|l| l.length()).sum();
            let walk = metres / 1.4;
            let p = self.who(id);
            let walk = if p.injuries.is_empty() {
                walk
            } else {
                walk / (1.0 - 0.45 * p.hampered(Part::Leg))
            };
            let sober = p.drunk < 0.25 || p.nature.honest + p.nature.diligent * 0.5 < 0.62;
            let can = p.car == Some(from)
                && !p.car_broken
                && p.jailed_until <= self.now
                && !matches!(plan.act, Act::Heal | Act::Burgle)
                && (self.bodied.is_empty() || !self.has_body(id));
            // A car left at the shop has to come home, however short the way.
            if (can && sober && (walk > 240.0 || uneasy || p.home != Some(from)))
                || matches!(plan.act, Act::Jail | Act::Heal | Act::Answer(_))
            {
                let s = legs
                    .iter()
                    .map(|l| l.length() / self.land.roads[l.road as usize].limit * 1.2 + 5.0)
                    .sum();
                (Mode::Drive, legs, s)
            } else {
                if uneasy {
                    along = self.walks_with(id, from, &legs);
                }
                (Mode::Walk, legs, walk)
            }
        };
        let seconds = (seconds * pace).max(5.0) as Time;
        self.land.places[from as usize].here.retain(|&o| o != id);
        if self.is_person(id) {
            self.mark_venue_dirty(from);
        }
        let own_car = mode == Mode::Drive && self.is_person(id) && self.who(id).car == Some(from);
        let mut arrive = self.now + seconds;
        let (mut crash, mut staged) = (false, false);
        if mode == Mode::Drive {
            self.driving[self.beings[id as usize].town as usize].push(id);
            staged = own_car && self.wants_to_be_hit(id) && self.rng.chance(0.5);
            if staged || own_car && self.rng.chance(self.crash_risk(id, &legs)) {
                crash = true;
                arrive = self.now + (seconds as f32 * self.rng.range(0.15, 0.9)) as Time;
            }
        } else if !self.is_person(id) {
            self.cross_roads(id, a, b, seconds as f32);
            if !self.beings[id as usize].alive {
                self.recycle_leg_buf(legs);
                self.recycle_why_buf(plan.why);
                return;
            }
        }
        let late = matches!(plan.act, Act::Work)
            && self.is_person(id)
            && self
                .who(id)
                .job
                .is_some_and(|j| self.jobs[j as usize].shift(self.now).0 < arrive);
        let b_ = &mut self.beings[id as usize];
        b_.trip = Some(Trip {
            plan,
            mode,
            legs,
            from: a,
            to: b,
            left: self.now,
            arrive,
            held: false,
            late,
            staged,
            crash,
        });
        if !self.travelling.contains(&id) {
            self.travelling.push(id);
        }
        self.alarm(id, arrive);
        if let Some(friend) = along {
            let place = self.beings[id as usize].trip.as_ref().map(|t| t.plan.place);
            self.interrupt(
                friend,
                Plan {
                    act: Act::Idle,
                    place: place.unwrap_or(from),
                    lasts: 5 * MINUTE,
                    why: vec![Why::Escorts],
                },
            );
        }
    }

    /// Ends the journey where it was going and starts what was planned there.
    pub(crate) fn arrive(&mut self, id: Id) {
        let Some(trip) = self.beings[id as usize].trip.take() else {
            return;
        };
        self.remove_travelling(id);
        if trip.mode == Mode::Drive {
            self.off_the_road(id);
        }
        let place = trip.plan.place;
        self.beings[id as usize].at = place;
        self.land.places[place as usize].here.push(id);
        if self.is_person(id) {
            self.mark_venue_dirty(place);
        }
        if self.is_player(id) {
            self.turns_up_again(id, place);
        }
        if trip.mode == Mode::Drive && self.is_person(id) {
            let from = trip.legs.first().map(|_| ());
            let p = self.who_mut(id);
            if from.is_some()
                && p.car.is_some()
                && !p.car_broken
                && !matches!(trip.plan.act, Act::Jail | Act::Heal | Act::Answer(_))
            {
                p.car = Some(place);
            }
        }
        if trip.mode != Mode::Drive {
            let t_wk = self.prof_on.then(Instant::now);
            self.walked(id, &trip.legs);
            if let Some(t) = t_wk {
                self.adv_prof.walked_ns += t.elapsed().as_nanos() as u64;
            }
            if self.beings[id as usize].alive {
                let t_pb = self.prof_on.then(Instant::now);
                self.passes_by(id, &trip.legs);
                if let Some(t) = t_pb {
                    self.adv_prof.passes_ns += t.elapsed().as_nanos() as u64;
                }
            }
            if self.is_person(id) && self.beings[id as usize].alive {
                let mid = trip.legs.get(trip.legs.len() / 2);
                self.may_lose_purse(id, mid.map(|l| (l.road, (l.s0 + l.s1) * 0.5)));
            }
        }
        if self.beings[id as usize].alive {
            let t_si = self.prof_on.then(Instant::now);
            self.steps_in(id, place);
            if let Some(t) = t_si {
                self.adv_prof.steps_ns += t.elapsed().as_nanos() as u64;
            }
        }
        let mut plan = trip.plan;
        let why = std::mem::take(&mut plan.why);
        self.recycle_leg_buf(trip.legs);
        self.recycle_why_buf(why);
        if self.beings[id as usize].alive && self.beings[id as usize].trip.is_none() {
            let t_bg = self.prof_on.then(Instant::now);
            self.begin(id, plan);
            if let Some(t) = t_bg {
                self.adv_prof.begin_ns += t.elapsed().as_nanos() as u64;
            }
        }
    }

    fn mass_speed(&self, id: Id) -> f32 {
        match self.beings[id as usize].soul {
            Soul::Animal(s) => s.nature().speed,
            Soul::Person(_) => 1.4,
        }
    }

    #[inline]
    fn remove_travelling(&mut self, id: Id) {
        if let Some(i) = self.travelling.iter().rposition(|&o| o == id) {
            self.travelling.swap_remove(i);
        }
    }

    pub(crate) fn off_the_road(&mut self, id: Id) {
        let t = self.beings[id as usize].town as usize;
        self.driving[t].retain(|&o| o != id);
        self.street.drop(id);
    }

    /// Breaks off whatever it is doing for something more pressing.
    pub(crate) fn interrupt(&mut self, id: Id, plan: Plan) {
        self.feel(id);
        if !self.beings[id as usize].alive {
            return;
        }
        if let Some(trip) = self.beings[id as usize].trip.take() {
            self.remove_travelling(id);
            if trip.mode == Mode::Drive {
                self.off_the_road(id);
            }
            // Counts as standing at the end it was nearer to.
            let half = trip.left + (trip.arrive - trip.left) / 2;
            let at = if self.now > half {
                trip.plan.place
            } else {
                self.beings[id as usize].at
            };
            self.recycle_leg_buf(trip.legs);
            self.recycle_why_buf(trip.plan.why);
            self.beings[id as usize].at = at;
            self.land.places[at as usize].here.push(id);
            if self.is_person(id) {
                self.mark_venue_dirty(at);
            }
        }
        self.settle_work(id);
        self.beings[id as usize].act = Act::Idle;
        self.beings[id as usize]
            .brain
            .end(End::Replaced, f64::from(self.now));
        self.set_off(id, plan);
    }

    fn citizen_routine(&self, id: Id) -> crate::living::wheel::RoutineTemplate8 {
        use crate::living::wheel::RoutineTemplate8;
        let p = self.who(id);
        if let Some(j) = p.job {
            RoutineTemplate8::from_job_with_lead(&self.jobs[j as usize])
        } else if p.student.is_some() {
            RoutineTemplate8::child(7.5, 7.5, 7.5, 15.0, 15.0, 22.0)
        } else if p.pension {
            RoutineTemplate8::retiree(8.0, 15.0, 15.0, 22.5)
        } else {
            RoutineTemplate8::worker(8.0, 8.0, 0.0, 15.0, 15.0, 22.5, 0)
        }
    }

    fn macro_wake_until(&self, id: Id, act: Act, lasts: Time) -> Time {
        use crate::living::trust::Pledge;
        use crate::living::wheel::{next_analytic_wake, next_need_wake};

        let now = self.now;
        let base_until = now.saturating_add(lasts.max(MINUTE));
        // Short errands (`Eat`, `EatOut`, `Shop`, `Soup`, `SeekWork`) and `Patrol`
        // run their real durations (`base_until`) so meals, shopping, job applications,
        // and police rounds execute promptly.
        let is_dwell = matches!(
            act,
            Act::Idle
                | Act::Sleep
                | Act::Park
                | Act::Bar
                | Act::Visit(_)
                | Act::Fish
                | Act::Study
                | Act::Make
                | Act::Cards
                | Act::Rest
        );
        if !is_dwell {
            return base_until;
        }

        let b = &self.beings[id as usize];
        let p = self.who(id);
        let asleep = matches!(act, Act::Sleep | Act::Rest);
        if b.hunger >= 0.80
            || (!asleep && b.tired >= 0.90)
            || p.jailed_until > now
            || lasts <= 10 * MINUTE
        {
            return base_until;
        }
        let now_s = f64::from(now);

        let mut appt_s = f64::INFINITY;
        if let Some(j) = p.job {
            let (start, end) = self.jobs[j as usize].shift(now);
            // Never extend an awake dwell inside an active shift or within 30 min pre-shift.
            if (start <= now && now < end)
                || (start > now && start.saturating_sub(30 * MINUTE) <= now)
            {
                return base_until;
            }
            if start > now {
                let leave = start.saturating_sub(30 * MINUTE);
                if leave > now {
                    appt_s = appt_s.min(f64::from(leave));
                }
            }
        }
        if let Some(d) = p.heart.date
            && d.at > now
        {
            let lead = d.at.saturating_sub(30 * MINUTE);
            if lead <= now {
                return base_until;
            }
            appt_s = appt_s.min(f64::from(lead));
        }
        for v in &p.vows {
            if matches!(v.what, Pledge::Meet(_)) && !v.came && v.by > now {
                let lead = v.by.saturating_sub(30 * MINUTE);
                if lead <= now {
                    return base_until;
                }
                appt_s = appt_s.min(f64::from(lead));
            }
        }

        let hr = if asleep {
            1.0 / (40.0 * HOUR as f64)
        } else {
            1.0 / (17.0 * HOUR as f64)
        };
        let tr = if asleep {
            -1.0 / (8.5 * HOUR as f64)
        } else {
            1.0 / (18.0 * HOUR as f64)
        };
        let lr = (0.4 + f64::from(p.nature.social)) / (55.0 * HOUR as f64);
        let need_s = next_need_wake(
            now_s,
            f64::from(b.hunger),
            hr,
            0.82,
            f64::from(b.tired),
            tr,
            0.90,
            f64::from(p.lonely),
            lr,
            0.98,
        );
        let routine = self.citizen_routine(id);

        if act == Act::Sleep {
            let wake_s = routine.next_wake_transition(now_s);
            let target_s = wake_s.min(need_s).min(appt_s);
            let cap = now.saturating_add(10 * HOUR);
            let target_t = (target_s.min(f64::from(cap)) as Time).max(now + MINUTE);
            return if target_t > base_until {
                target_t
            } else {
                base_until
            };
        }

        let mut macro_s = next_analytic_wake(now_s, routine, false, need_s, appt_s);
        // Merge short hops (< 4h) into the next coarse macro block only when unconstrained
        // by critical needs or appointments.
        if macro_s < now_s + f64::from(4 * HOUR) && macro_s < need_s && macro_s < appt_s {
            let next_slot = routine.next_macro_transition(macro_s + 60.0, false);
            macro_s = next_slot.min(need_s).min(appt_s);
        }

        let cap = now.saturating_add(9 * HOUR);
        let macro_t = (macro_s.min(need_s).min(appt_s).min(f64::from(cap)) as Time).max(now + MINUTE);
        if macro_t > base_until {
            macro_t
        } else {
            base_until
        }
    }

    /// Does `act` here for a while.
    pub(crate) fn start(&mut self, id: Id, act: Act, lasts: Time) {
        if self.routine_macros && self.is_person(id) && !self.is_player(id) {
            let until = self.macro_wake_until(id, act, lasts);
            let b = &mut self.beings[id as usize];
            b.act = act;
            b.since = self.now;
            b.until = until;
            self.alarm(id, until);
            return;
        }
        let b = &mut self.beings[id as usize];
        b.act = act;
        b.since = self.now;
        b.until = self.now + lasts.max(MINUTE);
        let mut until = b.until;
        if can_glance(act) {
            // Looks up when a need will have grown too strong to ignore.
            let (food, water) = match b.soul {
                Soul::Person(_) => (17.0, f32::INFINITY),
                Soul::Animal(s) => (s.nature().hunger_hours, s.nature().thirst_hours),
            };
            for (need, hours) in [(b.hunger, food), (b.thirst, water)] {
                let left = (GLANCE - need) * hours * HOUR as f32;
                if left > 0.0 && left < (until - self.now) as f32 {
                    until = self.now + left as Time + 1;
                }
            }
        }
        self.alarm(id, until);
    }

    /// How far along its road each traveller is, for drawing and for near misses.
    pub fn position(&self, id: Id) -> Vec2 {
        self.spot(id).0
    }

    /// Where it is and the way it looks, zero for no way in particular.
    pub(crate) fn spot(&self, id: Id) -> (Vec2, Vec2) {
        let b = &self.beings[id as usize];
        let Some(t) = &b.trip else {
            let place = &self.land.places[b.at as usize];
            // Spread out so that nobody stands inside another.
            let turn = id as f32 * 2.399;
            let r = if place.kind.wild() {
                place.size * (0.1 + 0.9 * (id % 13) as f32 / 13.0)
            } else {
                1.5 + (id % 5) as f32
            };
            let out = Vec2::new(turn.cos(), turn.sin());
            return (place.pos + out * r, Vec2::ZERO);
        };
        if t.held
            && let Some(p) = self.street.place_of(id, &self.land)
        {
            return p;
        }
        let part = (self.now.saturating_sub(t.left)) as f32 + self.rest;
        let part = (part / (t.arrive - t.left).max(1) as f32).clamp(0.0, 1.0);
        if t.mode == Mode::Wild || t.legs.is_empty() {
            return (t.from.lerp(t.to, part), (t.to - t.from).normalize_or_zero());
        }
        let total: f32 = t.legs.iter().map(|l| l.length()).sum();
        let mut go = total * part;
        for (i, l) in t.legs.iter().enumerate() {
            if go <= l.length() {
                let road = self.land.roads[l.road as usize];
                return match t.mode {
                    Mode::Drive => {
                        crate::living::street::way(&self.land, &t.legs, i, go, -road.lane())
                    }
                    _ => crate::living::street::on_foot(&self.land, &t.legs, i, go, id),
                };
            }
            go -= l.length();
        }
        (t.to, Vec2::ZERO)
    }

    /// Everybody within `radius`, alive and out in the world.
    pub fn near(&self, centre: Vec2, radius: f32) -> Vec<Id> {
        let r2 = radius * radius;
        let mut out = Vec::new();
        for p in &self.land.places {
            if p.here.is_empty() {
                continue;
            }
            let reach = radius + p.size + 6.0;
            if p.pos.distance_squared(centre) > reach * reach {
                continue;
            }
            for &id in &p.here {
                let b = &self.beings[id as usize];
                if b.alive && b.trip.is_none() && self.position(id).distance_squared(centre) < r2 {
                    out.push(id);
                }
            }
        }
        for &id in &self.travelling {
            let b = &self.beings[id as usize];
            if b.alive && b.trip.is_some() && self.position(id).distance_squared(centre) < r2 {
                out.push(id);
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    // ---- once an hour ----

    fn hourly(&mut self) {
        let t_hr = self.prof_on.then(Instant::now);
        let today = self.now / DAY;
        let h = self.now % DAY / HOUR;
        let t_s = self.prof_on.then(Instant::now);
        for j in 0..self.jobs.len() {
            let job = &self.jobs[j];
            if job.holder.is_none()
                || job.settled >= today + 1
                || (job.settled == today && h < job.start + job.hours)
            {
                continue;
            }
            self.settle_shift(j);
        }
        if let Some(t) = t_s {
            self.adv_prof.settle_ns += t.elapsed().as_nanos() as u64;
        }
        let grows = self.season().growth();
        for p in &mut self.land.places {
            if p.grass_max > 0.0 {
                p.grass = (p.grass + p.grass_max * 0.0022 * grows).min(p.grass_max);
            }
            if p.kind == PlaceKind::Diner && h == 21 {
                p.scraps = (p.scraps + 2.5).min(6.0);
            } else if h == 8 {
                p.scraps = 0.0;
            }
        }
        self.small_life();
        let t_lv = self.prof_on.then(Instant::now);
        self.love_hour(h, today);
        if let Some(t) = t_lv {
            self.adv_prof.love_ns += t.elapsed().as_nanos() as u64;
        }
        let t_in = self.prof_on.then(Instant::now);
        self.inner_hour();
        if let Some(t) = t_in {
            self.adv_prof.inner_ns += t.elapsed().as_nanos() as u64;
        }
        // Prune any trips cleared outside world/city (e.g. player/law).
        let beings = &self.beings;
        self.travelling.retain(|&i| {
            let b = &beings[i as usize];
            b.alive && b.trip.is_some()
        });
        let t_wy = self.prof_on.then(Instant::now);
        self.ways_hour(h);
        if let Some(t) = t_wy {
            self.adv_prof.ways_ns += t.elapsed().as_nanos() as u64;
        }
        self.circles_hour(h);
        let t_st = self.prof_on.then(Instant::now);
        self.stuff_hour(h, today);
        if let Some(t) = t_st {
            self.adv_prof.stuff_ns += t.elapsed().as_nanos() as u64;
        }
        let t_dg = self.prof_on.then(Instant::now);
        self.danger_hour();
        if let Some(t) = t_dg {
            self.adv_prof.danger_ns += t.elapsed().as_nanos() as u64;
        }
        if let Some(days) = self
            .rules
            .keeps
            .filter(|_| h == 4 && today.is_multiple_of(7))
        {
            self.forget(days);
        }
        self.player_hour();
        if h == 18 {
            self.guests_come();
        }
        let now = self.now;
        self.carcasses
            .retain(|c| c.meat > 0.1 && now - c.since < 5 * DAY);
        if h == 8 && today.is_multiple_of(7) && today > 0 {
            self.rent_day();
        }
        if h == 4 {
            if self.rumor_ring_replace
                && let Some(board) = self.rumor_board.as_mut()
            {
                board.decay_all(self.now as f32, 7.0 * DAY as f32);
            }
            for t in 0..self.land.towns.len() as u16 {
                if !self.rules.closed {
                    self.wander_in(t);
                }
                self.market_day(t);
                self.hens[t as usize] =
                    (self.hens[t as usize] + u32::from(today.is_multiple_of(3))).min(24);
                // The state keeps the clinic and the police going.
                let short = 3_000_000 - self.town_cash[t as usize];
                if short > 0 {
                    self.pay(Purse::Outside, Purse::Town(t), short);
                }
            }
        }
        if h == 10 && today % 7 == 3 {
            for t in 0..self.land.towns.len() as u16 {
                self.newcomer(t);
            }
        }
        if self.venue_csr_meet {
            if !self.venue_csr_seeded {
                self.init_venue_csr();
            }
            if self.venue_csr.has_dirty() {
                let _ = self.dispatch_dirty_venue_meets();
            }
        }
        if let Some(t) = t_hr {
            self.adv_prof.hourly_ns += t.elapsed().as_nanos() as u64;
        }
    }

    pub fn die(&mut self, id: Id, by: Option<Id>, cause: EventId) {
        let b = &mut self.beings[id as usize];
        if !b.alive {
            return;
        }
        b.alive = false;
        b.health = 0.0;
        b.stamp += 1;
        let (at, hungry) = (b.at, b.hunger >= 1.0);
        let trip = b.trip.take();
        let pos = self.land.places[at as usize].pos;
        if let Some(trip) = trip {
            let mode = trip.mode;
            self.recycle_leg_buf(trip.legs);
            self.recycle_why_buf(trip.plan.why);
            self.remove_travelling(id);
            if mode == Mode::Drive {
                self.off_the_road(id);
            }
        } else {
            self.land.places[at as usize].here.retain(|&o| o != id);
            if self.is_person(id) {
                self.mark_venue_dirty(at);
            }
        }
        if self.is_person(id) {
            self.people.retain(|&o| o != id);
            let cause = if cause != 0 {
                cause
            } else if hungry {
                self.beings[id as usize].threads.money
            } else {
                self.beings[id as usize].threads.body
            };
            let ill = self.book.events[cause as usize].what == What::FellIll;
            let old = cause == 0 && self.who(id).age > 72;
            let e = self.note(
                What::Died,
                id,
                by,
                Some(at),
                cause,
                if hungry {
                    1
                } else if ill {
                    2
                } else if old {
                    3
                } else {
                    0
                },
            );
            if let Some(j) = self.who_mut(id).job.take() {
                self.jobs[j as usize].holder = None;
            }
            for f in &mut self.firms {
                if f.boss == Some(id) {
                    f.boss = None;
                }
            }
            for i in 0..self.folk.len() {
                if let Some(t) = self.folk[i]
                    .ties
                    .iter_mut()
                    .find(|t| t.who == id && t.friends)
                {
                    t.because = e;
                    self.folk[i].lonely = 1.0;
                }
            }
            self.leave_behind(id, e);
        } else {
            let of = &self.beings[id as usize];
            let Soul::Animal(s) = of.soul else { return };
            let town = of.town;
            self.wild[town as usize][s as usize] -= 1;
            let mut event = cause;
            if by.is_none() && cause == 0 {
                let cause = self.beings[id as usize].threads.body;
                event = self.note(What::Starved, id, None, Some(at), cause, i64::from(hungry));
            }
            self.carcasses.push(Carcass {
                place: at,
                pos,
                of: id,
                meat: s.nature().mass * 0.6,
                since: self.now,
                event,
            });
            self.mourn_pet(id, event);
            if self.count(town, s) == 0 && self.carries(town, s) > 0 {
                self.note(What::DiedOut, id, None, Some(at), event, 0);
            }
        }
    }
}

#[cfg(test)]
mod turbo_tests {
    use super::*;

    #[test]
    fn alarm_at_wheel_now_routes_to_heap_and_invalidates_prior_wheel_entry() {
        let mut w = World::small(7);
        w.enable_turbo();
        w.advance(HOUR);
        let id = *w.people.first().expect("living citizen");
        let now = w.now;
        let wheel_now = w.phase_wheel.as_ref().expect("wheel").now_s();
        assert_eq!(wheel_now, f64::from(now));

        // Queue a future wake in the wheel, then override it with an immediate alarm at wheel.now_s().
        w.alarm(id, now + 500);
        let stale_before = w.phase_wheel.as_ref().expect("wheel").stats().2;
        w.alarm(id, now);
        let immediate_stamp = w.beings[id as usize].stamp;
        assert!(
            w.wheel_due
                .iter()
                .any(|&Reverse((at, st, who))| at == now && st == immediate_stamp && who == id),
            "alarm at wheel.now_s() must route through wheel_due fallback"
        );
        assert!(w.alarms.is_empty(), "heap must remain empty under PhaseWheel");

        // events_until(now) must dispatch the immediate wake before exiting.
        w.events_until(now);
        assert!(
            !w.wheel_due
                .iter()
                .any(|&Reverse((_, st, who))| st == immediate_stamp && who == id),
            "immediate wake at wheel.now_s() must be dispatched before events_until exits"
        );

        // Advancing past the superseded +500s wake must skip the invalidated wheel node.
        let mut due = Vec::new();
        w.phase_wheel
            .as_mut()
            .expect("wheel")
            .advance_to(f64::from(now + 600), &mut due);
        assert!(
            due.iter().all(|d| d.agent_id != id),
            "superseded wheel wake for citizen {id} must be invalidated, got {due:?}"
        );
        let stale_after = w.phase_wheel.as_ref().expect("wheel").stats().2;
        assert!(stale_after > stale_before, "expected invalidated wheel entry to count as stale");
    }

    #[test]
    fn sweep_feel_batch_resets_asleep_buffer_and_preserves_sleep_state() {
        let mut w = World::small(13);
        w.enable_turbo();
        let _ = w.sweep_feel_batch();
        let _ = w.sweep_feel_batch();
        let soa = w.feel_soa.as_ref().expect("feel_soa");
        assert_eq!(soa.asleep.len(), soa.hunger.len());
        assert_eq!(soa.asleep.len(), soa.last_t.len());
    }

    #[test]
    fn wheel_watermark_and_non_dyadic_tick_routing() {
        let mut w = World::small(11);
        w.phase_wheel = Some(crate::living::wheel::PhaseWheel::with_config(
            w.beings.len().max(64),
            7, // non-dyadic slot count where f64 bucket_end can drift from tick_of
            DAY as f64,
        ));
        let id = *w.people.first().expect("living citizen");
        let id2 = w.people[1];

        // Schedule a pending intra-bucket alarm at 337 while wheel_now is 0.
        w.alarm(id, 337);
        // Verify tick_of boundary: with default 256 slots tick_s = 337.5, tick_of(337) == 0, tick_of(338) == 1.
        let mut wd = World::small(11);
        wd.enable_phase_wheel();
        wd.wheel_due.clear();
        let pid = *wd.people.first().expect("living citizen");
        let pid2 = wd.people[1];
        wd.alarm(pid, 337);
        assert_eq!(
            wd.wheel_due.peek().map(|r| r.0.0),
            Some(337),
            "t=337 must sit in wheel_due when tick_s=337.5"
        );
        // Schedule t=338 (tick 1 > current_tick 0): must route into the wheel.
        wd.alarm(pid2, 338);
        assert!(
            wd.wheel_due.iter().all(|r| r.0.2 != pid2),
            "t=338 must route to the phase wheel"
        );
        // Advance to 337: wheel.now_s() must not overshoot 337 into 338.
        wd.events_until(337);
        assert_eq!(wd.now, 337);
        assert_eq!(
            wd.phase_wheel.as_ref().expect("wheel").now_s(),
            337.0,
            "wheel.now_s() must stop at pending wake t=337"
        );
        // Now re-alarming pid at 337 stays in wheel_due, while 338 goes to the wheel.
        wd.alarm(pid, 337);
        assert!(wd.wheel_due.iter().any(|r| r.0.2 == pid && r.0.0 == 337));
        wd.alarm(pid, 338);
        assert_eq!(
            wd.phase_wheel.as_ref().expect("wheel").tick_of(338.0),
            1
        );
        wd.events_until(338);
        assert_eq!(wd.now, 338);

        // Non-dyadic wheel stays consistent when advancing through a full hour.
        let tick_s = w.phase_wheel.as_ref().expect("wheel").tick_s();
        let probe = (tick_s * 1.0) as Time;
        w.alarm(id2, probe);
        w.events_until(HOUR);
        assert_eq!(w.now, HOUR);
    }

    #[test]
    fn sweep_feel_batch_preserves_starvation_clamps_and_does_not_mutate_mood_cache() {
        let mut w = World::small(13);
        w.enable_phase_wheel();
        w.advance(DAY);
        let id = *w.people.first().expect("living citizen");
        let Soul::Person(pi) = w.beings[id as usize].soul else {
            unreachable!()
        };
        w.beings[id as usize].hunger = 1.25;
        w.beings[id as usize].tired = 1.15;
        w.folk[pi as usize].invalidate_mood();
        let _ = w.sweep_feel_batch();
        let soa = w.feel_soa.as_ref().expect("feel_soa");
        assert!(
            soa.hunger[0] > 1.0 && soa.hunger[0] <= 1.5,
            "expected hunger in (1.0, 1.5], got {}",
            soa.hunger[0]
        );
        assert!(
            soa.tired[0] > 1.0 && soa.tired[0] <= 1.3,
            "expected tired in (1.0, 1.3], got {}",
            soa.tired[0]
        );
        // Verify `mood_cached` state was not mutated by `sweep_feel_batch`.
        assert!(
            w.folk[pi as usize].mood_ref < 0.0,
            "sweep_feel_batch must not populate mood_cached (got mood_ref={})",
            w.folk[pi as usize].mood_ref
        );
    }

    #[test]
    fn route_pooled_and_route_table_match_land_route_bit_for_bit() {
        for edge in [false, true] {
            let mut land = Land::quarter(1, if edge { 0 } else { 5 }, 150, Vec2::new(-1200.0, 900.0), edge);
            land.warm_ways();
            let rt = Arc::new(RouteTable::from_land(&land).expect("small quarter route table"));
            assert!(rt.matches_exact(&land));
            let mut w = World::empty(land.clone(), 42);
            w.route_table = Some(rt);

            let n = w.land.places.len() as PlaceId;
            let step = (n / 29).max(1);
            let mut checked = 0usize;
            let mut from = 0;
            while from < n {
                let mut to = 0;
                while to < n {
                    let expected = land.route(from, to);
                    let got = w.route_pooled(from, to);
                    assert_eq!(
                        got.len(),
                        expected.len(),
                        "edge={edge} ({from}->{to}) len mismatch"
                    );
                    for (g, e) in got.iter().zip(&expected) {
                        assert_eq!(
                            (g.road, g.s0.to_bits(), g.s1.to_bits()),
                            (e.road, e.s0.to_bits(), e.s1.to_bits()),
                            "edge={edge} ({from}->{to}) leg bit mismatch"
                        );
                    }
                    let exp_d = land.route_dist(from, to);
                    let got_d = w.route_dist_fast(from, to);
                    assert_eq!(
                        got_d.to_bits(),
                        exp_d.to_bits(),
                        "edge={edge} ({from}->{to}) dist bit mismatch"
                    );
                    w.recycle_leg_buf(got);
                    checked += 1;
                    to += step;
                }
                from += step;
            }
            assert!(checked >= 400, "expected thorough pair coverage, got {checked}");
            assert!(
                w.leg_pool.len() == 1,
                "repeated take/recycle should reuse 1 buffer, got {}",
                w.leg_pool.len()
            );
        }

        // End-to-end trip lifecycle recycles buffers and stays bounded.
        let mut w = World::small(7);
        w.advance(2 * DAY);
        assert!(w.tally.trips > 100);
        assert!(w.leg_pool.len() <= 64);
        assert!(w.why_pool.len() <= 64);
    }

    #[test]
    fn route_table_handles_large_scale_ties_and_invalidates_on_road_edits() {
        // 1. Scale-aware tie margin: two 100-hop chains of ~800 km that differ
        // only by f32 summation reassociation (> 1 cm) must fall back to exact walk.
        let hops = 100usize;
        let mut land = Land::default();
        // Node 0 = start_a, Node 1 = start_b, Node 2 = goal_a, Node 3 = goal_b.
        // Chain A: 0 -> 4..103 -> 2 (100 hops of 8000.146 m)
        // Chain B: 1 -> 104..203 -> 3 (100 hops of 8000.1465 m)
        let n_nodes = 4 + 2 * (hops - 1);
        land.nodes = vec![Vec2::ZERO; n_nodes];
        let mut push_road = |a: NodeId, b: NodeId, length: f32, limit: f32| -> u32 {
            let id = land.roads.len() as u32;
            land.roads.push(Road {
                a,
                b,
                length,
                limit,
                half: 5.0,
            });
            id
        };
        let r_from = push_road(0, 1, 200.0, 10.0);
        let r_to = push_road(2, 3, 200.0, 10.0);
        let mut prev = 0u32;
        for i in 0..(hops - 1) {
            let next = (4 + i) as u32;
            push_road(prev, next, 8000.146, 10.0);
            prev = next;
        }
        push_road(prev, 2, 8000.146, 10.0);
        let mut prev = 1u32;
        for i in 0..(hops - 1) {
            let next = (4 + (hops - 1) + i) as u32;
            push_road(prev, next, 8000.1465, 10.0);
            prev = next;
        }
        push_road(prev, 3, 8000.1465, 10.0);

        use crate::living::land::{Place, Town as LandTown};
        land.places.push(Place {
            name: "from".into(),
            kind: PlaceKind::Home,
            town: 0,
            pos: Vec2::ZERO,
            size: 5.0,
            road: r_from,
            along: 80.0,
            grass: 0.0,
            grass_max: 0.0,
            scraps: 0.0,
            small: Default::default(),
            house: None,
            floor: 0,
            here: Vec::new(),
        });
        land.places.push(Place {
            name: "to".into(),
            kind: PlaceKind::Grocery,
            town: 0,
            pos: Vec2::ZERO,
            size: 5.0,
            road: r_to,
            along: 77.7,
            grass: 0.0,
            grass_max: 0.0,
            scraps: 0.0,
            small: Default::default(),
            house: None,
            floor: 0,
            here: Vec::new(),
        });
        land.towns.push(LandTown {
            name: "test".into(),
            worth: 1.0,
            places: 0..2,
        });
        land.finish();
        land.warm_ways();

        let rt = Arc::new(RouteTable::from_land(&land).expect("202-node route table"));
        let expected = land.route(0, 1);
        let mut got = Vec::new();
        rt.route_into(&land, 0, 1, &mut got);
        assert_eq!(got, expected, "large-scale tie must match Land::route bit-for-bit");

        // 2. Road-geometry mutation invalidates cached RouteTable on World.
        let mut w = World::small(3);
        let n_places = w.land.places.len() as PlaceId;
        let (p0, p1) = (0, n_places - 1);
        let legs_before = w.route_pooled(p0, p1);
        assert!(w.route_table.is_some());
        let len_before: f32 = legs_before.iter().map(|l| l.length()).sum();
        w.recycle_leg_buf(legs_before);

        // Dramatically lengthen every road so road geometry changes while counts stay identical.
        for r in &mut w.land.roads {
            r.length *= 3.0;
        }
        let legs_after = w.route_pooled(p0, p1);
        let len_after: f32 = legs_after.iter().map(|l| l.length()).sum();
        assert!(
            len_after > len_before * 2.0,
            "edited road lengths must invalidate stale RouteTable (before={len_before}, after={len_after})"
        );
        let dist_after = w.route_dist_fast(p0, p1);
        assert!(
            (dist_after - len_after).abs() < 1e-2,
            "route_dist_fast must reflect edited roads (dist={dist_after}, legs={len_after})"
        );
    }

    #[test]
    fn dirty_venue_csr_marks_dirty_on_arrive_depart_and_interrupt_and_enforces_6h_cooldown() {
        let mut w = World::small(7);
        let m0 = w.all_money();
        w.enable_venue_csr_meet();
        assert!(w.is_venue_csr_meet_enabled());
        assert!(w.is_turbo());

        let a = w.people[0];
        let b = w.people[1];
        let c = w.people[2];
        let venue = w
            .land
            .places
            .iter()
            .position(|p| p.here.is_empty() && !p.kind.wild())
            .expect("empty town venue") as PlaceId;
        let venue2 = w
            .land
            .places
            .iter()
            .enumerate()
            .position(|(i, p)| i as PlaceId != venue && p.here.is_empty() && !p.kind.wild())
            .expect("second empty town venue") as PlaceId;

        let t0 = 12 * HOUR;
        w.now = t0;
        for id in [a, b, c] {
            w.beings[id as usize].felt = t0;
            w.beings[id as usize].hunger = 0.1;
            w.beings[id as usize].tired = 0.1;
            w.beings[id as usize].health = 1.0;
            let p = w.who_mut(id);
            p.car = None;
            p.drunk = 0.0;
            p.nature.hot = 0.1;
            p.nature.kind = 0.8;
        }
        w.who_mut(a).ties.retain(|t| t.who != b);
        w.who_mut(a).sync_tie_cache();
        w.who_mut(b).ties.retain(|t| t.who != a);
        w.who_mut(b).sync_tie_cache();

        // Departure marks origin venue dirty.
        let from_a = w.beings[a as usize].at;
        w.venue_csr.clear_dirty();
        assert!(!w.venue_csr.has_dirty());
        w.set_off(
            a,
            Plan {
                act: Act::Idle,
                place: venue,
                lasts: 2 * HOUR,
                why: Vec::new(),
            },
        );
        assert!(w.beings[a as usize].trip.is_some());
        assert!(
            w.venue_csr.is_dirty(from_a as usize),
            "set_off departure must mark origin venue dirty"
        );

        // Arrival with singleton marks venue dirty and skips small (< 2).
        w.venue_csr.clear_dirty();
        w.arrive(a);
        assert!(w.venue_csr.is_dirty(venue as usize));
        let s1 = w.dispatch_dirty_venue_meets();
        assert_eq!(s1.dirty_venues_visited, 1);
        assert_eq!(s1.skipped_small, 1);
        assert_eq!(s1.pairs_emitted, 0);

        // Second citizen arrives -> dirty venue emits (a, b) and updates real ties.
        w.set_off(
            b,
            Plan {
                act: Act::Idle,
                place: venue,
                lasts: 2 * HOUR,
                why: Vec::new(),
            },
        );
        w.venue_csr.clear_dirty();
        w.arrive(b);
        assert!(w.venue_csr.is_dirty(venue as usize));
        let s2 = w.dispatch_dirty_venue_meets();
        assert_eq!(s2.dirty_venues_visited, 1);
        assert_eq!(s2.pairs_emitted, 1);
        assert_eq!(s2.skipped_cooldown, 0);
        assert!(
            w.who(a).tie(b).is_some_and(|t| t.met == t0),
            "live World::meet must record meeting at t0"
        );

        // 1 second before 6 * HOUR cooldown expires -> blocked in O(1).
        w.now = t0 + 6 * HOUR - 1;
        w.mark_venue_dirty(venue);
        let s3 = w.dispatch_dirty_venue_meets();
        assert_eq!(s3.dirty_venues_visited, 1);
        assert_eq!(s3.pairs_emitted, 0);
        assert_eq!(s3.skipped_cooldown, 1);

        // Exactly at +6 * HOUR -> eligible again and updates tie timestamp.
        w.now = t0 + 6 * HOUR;
        w.mark_venue_dirty(venue);
        let s4 = w.dispatch_dirty_venue_meets();
        assert_eq!(s4.dirty_venues_visited, 1);
        assert_eq!(s4.pairs_emitted, 1);
        assert_eq!(s4.skipped_cooldown, 0);
        assert!(
            w.who(a).tie(b).is_some_and(|t| t.met == t0 + 6 * HOUR),
            "meeting must re-enable at exact 6 * HOUR boundary"
        );

        // Mid-trip interrupt marks the drop-off venue dirty (`Act::Sleep` at `from_c`
        // prevents `set_off_inner` and `meet_people` from marking `from_c`, isolating
        // `interrupt`'s own `mark_venue_dirty`).
        let from_c = w.beings[c as usize].at;
        w.set_off(
            c,
            Plan {
                act: Act::Idle,
                place: venue2,
                lasts: HOUR,
                why: Vec::new(),
            },
        );
        assert!(w.beings[c as usize].trip.is_some());
        w.venue_csr.clear_dirty();
        w.interrupt(
            c,
            Plan {
                act: Act::Sleep,
                place: from_c,
                lasts: HOUR,
                why: Vec::new(),
            },
        );
        assert!(
            w.venue_csr.is_dirty(from_c as usize),
            "interrupt mid-trip must mark drop-off venue dirty"
        );
        assert_eq!(w.all_money(), m0, "money must remain strictly conserved");
    }

    #[test]
    fn dirty_venue_csr_live_world_determinism_money_conservation_and_fold_roundtrip() {
        let run_csr = |direct_field: bool| {
            let mut w = World::small(19);
            let m0 = w.all_money();
            if direct_field {
                w.venue_csr_meet = true;
            } else {
                w.enable_venue_csr_meet();
            }
            w.advance(3 * DAY);
            assert_eq!(w.all_money(), m0, "CSR money drift");
            for (eid, ev) in w.book.events.numbered().skip(1) {
                assert!(ev.cause < eid, "causal order violated: ev={eid} cause={}", ev.cause);
            }
            let stats = w.venue_csr_stats();
            assert!(
                stats.dirty_venues_visited > 0 && stats.pairs_emitted > 0,
                "live CSR must visit dirty venues and emit pairs, got {stats:?}"
            );
            let digest = w
                .people
                .iter()
                .filter(|&&id| w.beings[id as usize].alive)
                .fold(0xcbf2_9ce4_8422_2325u64, |h, &id| {
                    let p = w.who(id);
                    h.wrapping_mul(0x100_0000_01b3)
                        ^ u64::from(id)
                        ^ (p.money as u64)
                        ^ (p.ties.len() as u64).rotate_left(17)
                });
            (
                w.now,
                w.all_money(),
                w.people.len(),
                w.book.events.len(),
                w.tally.decisions,
                stats,
                digest,
            )
        };

        let r1 = run_csr(false);
        let r2 = run_csr(false);
        assert_eq!(r1, r2, "wired DirtyVenueCsr path must be bit-for-bit deterministic");
        // Direct field opt-in matches `enable_venue_csr_meet()` bit-for-bit.
        let d1 = run_csr(true);
        let d2 = run_csr(true);
        assert_eq!(d1, d2, "direct venue_csr_meet field opt-in must be deterministic");
        assert_eq!(
            d1, r1,
            "direct venue_csr_meet = true must match enable_venue_csr_meet() bit-for-bit"
        );

        // Fold / unfold round-trip adds zero bytes and preserves money + CSR cooldown seeding.
        let mut wf = World::small(23);
        let m0 = wf.all_money();
        wf.enable_venue_csr_meet();
        wf.advance(DAY);
        assert_eq!(wf.all_money(), m0);
        let land = wf.land.clone();
        let bytes = wf.fold();
        let mut wu = World::unfold(land, &bytes);
        assert!(!wu.is_venue_csr_meet_enabled());
        wu.enable_venue_csr_meet();
        wu.advance(DAY);
        assert_eq!(wu.all_money(), m0, "money drift after CSR fold/unfold");
        assert!(wu.venue_csr_stats().pairs_emitted > 0);

        // Non-lossy `enable_turbo()` remains bit-exact with stock World.
        let mut stock = World::small(7);
        stock.advance(2 * DAY);
        let mut turbo = World::small(7);
        turbo.enable_turbo();
        turbo.advance(2 * DAY);
        assert_eq!(turbo.all_money(), stock.all_money());
        assert_eq!(turbo.people.len(), stock.people.len());
        assert_eq!(turbo.book.events.len(), stock.book.events.len());
    }

    #[test]
    fn dirty_venue_csr_empty_and_shrunk_worlds_never_panic() {
        // 1. Completely empty world (0 places, 0 beings).
        let mut empty = World::empty(Land::default(), 1);
        empty.enable_venue_csr_meet();
        empty.mark_venue_dirty(0);
        let s0 = empty.dispatch_dirty_venue_meets();
        assert_eq!(s0, crate::living::batch::MeetBatchStats::default());
        empty.advance(2 * HOUR);
        assert_eq!(empty.now, 2 * HOUR);

        // 2. Direct unseeded `venue_csr_meet = true` on empty world.
        let mut unseeded = World::empty(Land::default(), 2);
        unseeded.venue_csr_meet = true;
        assert_eq!(
            unseeded.dispatch_dirty_venue_meets(),
            crate::living::batch::MeetBatchStats::default()
        );

        // 3. Shrunk places and shrunk beings after dirtying high venue indices.
        let mut shrunk = World::small(5);
        shrunk.enable_venue_csr_meet();
        let hi = (shrunk.land.places.len() - 1) as PlaceId;
        shrunk.mark_venue_dirty(hi);
        shrunk.land.places.truncate(2);
        let _ = shrunk.dispatch_dirty_venue_meets();
        assert_eq!(shrunk.venue_csr.venues(), 2);

        shrunk.beings.truncate(3);
        shrunk.people.retain(|&id| (id as usize) < 3);
        for p in &mut shrunk.land.places {
            p.here.retain(|&id| (id as usize) < 3);
        }
        shrunk.mark_venue_dirty(0);
        let _ = shrunk.dispatch_dirty_venue_meets();
    }
}
