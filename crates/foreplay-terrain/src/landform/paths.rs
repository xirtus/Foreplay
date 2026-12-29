// SPDX-License-Identifier: MPL-2.0
//! Paths that riders, hikers and animals wear into finished land.
//!
//! Places worth reaching are spread over the map and joined to their
//! neighbours. Each kind of traffic then takes the way that is cheapest for it:
//!
//! - A [`PathKind::Track`] is a rough two-rut road that keeps to gentle ground.
//! - A [`PathKind::Bike`] trail winds along the slope, with rollers, berms and jumps.
//! - A [`PathKind::Animal`] trail is narrow and faint, crosses steep slopes and
//!   threads between trees.
//! - A [`PathKind::Climb`] goes up a wall on small ledges, a hop apart.
//!
//! Walls also get small broken shelves all over, so there is more than one way up.
//!
//! Ground that is already trodden is easier to walk, so paths join up and
//! branch instead of running side by side.

use std::collections::{BTreeMap, BinaryHeap};

use bevy_math::{IVec2, Vec2, Vec3};
use causeway::bmx::{BmxSection, BmxTrailProfile};
use serde::{Deserialize, Serialize};

use super::{
    CarveOutput, FormedRoute, JumpLine, PlacedJump, RouteStation, fill_rows, fractal,
    jump::place_jumps,
    route::{Formed, resample},
    smoothstep,
    wear::{WearAt, wear},
};
use crate::{
    HeightField,
    noise::{fold_seed_u64, hash2_unit},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum PathKind {
    Track,
    Bike,
    Animal,
    Climb,
}

/// Which paths to wear into the land, and how many.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PathNetwork {
    /// Usual distance between the places that bike trails join.
    pub spacing_m: f32,
    /// How common each kind is. `0` leaves it out, `1` is usual.
    pub tracks: f32,
    pub bikes: f32,
    pub animals: f32,
    pub climbs: f32,
    /// Share of every wall that is broken into small shelves to climb on.
    pub shelves: f32,
    /// Width of the paths, `1` is usual. Popular or eroded ones are wider.
    pub width: f32,
    /// Jumps on each long enough bike trail.
    pub jumps: Option<JumpLine>,
    /// Trees and boulders already placed, as X, Z and radius in metres. Paths
    /// go between them.
    pub obstacles: Vec<[f32; 3]>,
    /// Spots that trails and climbs must reach, such as a cave mouth, as X and Z.
    pub places: Vec<[f32; 2]>,
    /// Height of the sea, if there is one. Paths stay out of it.
    pub sea_m: Option<f32>,
    pub seed: u64,
}

impl Default for PathNetwork {
    fn default() -> Self {
        Self {
            spacing_m: 80.0,
            tracks: 1.0,
            bikes: 1.0,
            animals: 1.0,
            climbs: 1.0,
            shelves: 0.7,
            width: 1.0,
            jumps: Some(JumpLine {
                count: 2,
                lip_height_m: 0.9,
                takeoff_deg: 34.0,
                speed_mps: 6.5,
                ..Default::default()
            }),
            obstacles: Vec::new(),
            places: Vec::new(),
            sea_m: None,
            seed: 11,
        }
    }
}

/// A foothold on a climb.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Ledge {
    pub center: Vec3,
    pub along_m: f32,
    pub length_m: f32,
    pub width_m: f32,
}

/// One worn path. Where it meets another path or a road, that one carries on.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LandPath {
    pub kind: PathKind,
    pub half_width_m: f32,
    pub length_m: f32,
    pub stations: Vec<RouteStation>,
    pub jumps: Vec<PlacedJump>,
    /// Footholds in climbing order; only climbs have them.
    pub ledges: Vec<Ledge>,
}

struct Traits {
    half_width: f32,
    /// Grade along the path that it still takes with ease.
    grade: f32,
    /// Cost of slope across the path, and the most of it the traffic stands.
    side: [f32; 2],
    /// Strength and width of the small detours it makes.
    wander: [f32; 2],
    water: f32,
    /// Distance between places it joins, in spacings.
    reach: f32,
    /// Rounds of smoothing for its bends, and metres of smoothing for its grade.
    round: [usize; 2],
}

const fn traits(kind: PathKind) -> Traits {
    match kind {
        PathKind::Track => Traits {
            half_width: 1.35,
            grade: 0.20,
            side: [2.2, 0.5],
            wander: [0.7, 34.0],
            water: 6.0,
            reach: 1.9,
            round: [7, 5],
        },
        PathKind::Bike => Traits {
            half_width: 0.55,
            grade: 0.12,
            side: [0.6, 1.3],
            wander: [7.0, 21.0],
            water: 2.0,
            reach: 0.55,
            round: [4, 3],
        },
        PathKind::Animal => Traits {
            half_width: 0.20,
            grade: 0.42,
            side: [0.15, 1.5],
            wander: [3.5, 9.0],
            water: 2.0,
            reach: 0.7,
            round: [2, 1],
        },
        PathKind::Climb => Traits {
            half_width: 0.42,
            grade: 0.55,
            side: [0.05, 2.6],
            wander: [0.8, 6.0],
            water: 4.0,
            reach: 0.32,
            round: [1, 0],
        },
    }
}

const KINDS: [PathKind; 4] = [
    PathKind::Track,
    PathKind::Bike,
    PathKind::Animal,
    PathKind::Climb,
];
/// What trodden ground costs next to fresh ground.
const TRODDEN: f32 = 0.35;
/// Usual length of a ledge on a climb, and the open wall to hop to the next.
const LEDGE_M: f32 = 2.4;
const HOP_M: f32 = 0.7;

/// Coarse copy of the land that the search runs on.
struct Plan {
    origin: Vec2,
    height: Vec<f32>,
    water: Vec<f32>,
    /// Extra cost around obstacles.
    blocked: Vec<f32>,
    /// Cost of brush and broken ground, which makes the current kind wind.
    detour: Vec<f32>,
    /// How many paths use a cell, and the first kind that did.
    passes: Vec<u16>,
    first: Vec<Option<PathKind>>,
    road: Vec<bool>,
    /// Ground close to a path, which a line of its own keeps away from.
    crowded: Vec<bool>,
    cols: i32,
    rows: i32,
    cell: f32,
    seed: u32,
}

impl Plan {
    fn new(origin: Vec2, cols: i32, rows: i32, cell: f32, seed: u32) -> Self {
        let count = (cols * rows) as usize;
        Self {
            origin,
            height: Vec::with_capacity(count),
            water: Vec::with_capacity(count),
            blocked: vec![0.0; count],
            detour: vec![0.0; count],
            passes: vec![0; count],
            first: vec![None; count],
            road: vec![false; count],
            crowded: vec![false; count],
            cols,
            rows,
            cell,
            seed,
        }
    }

    fn at(&self, p: IVec2) -> usize {
        (p.y * self.cols + p.x) as usize
    }

    fn cell_of(&self, p: Vec2) -> IVec2 {
        ((p - self.origin) / self.cell)
            .round()
            .as_ivec2()
            .clamp(IVec2::ZERO, IVec2::new(self.cols - 1, self.rows - 1))
    }

    fn world(&self, p: IVec2) -> Vec2 {
        self.origin + p.as_vec2() * self.cell
    }

    fn slope(&self, p: IVec2) -> Vec2 {
        let top = IVec2::new(self.cols - 1, self.rows - 1);
        let h = |d: IVec2| self.height[self.at((p + d).clamp(IVec2::ZERO, top))];
        Vec2::new(h(IVec2::X) - h(-IVec2::X), h(IVec2::Y) - h(-IVec2::Y)) / (2.0 * self.cell)
    }

    fn brush(&mut self, kind: PathKind) {
        let [strength, period] = traits(kind).wander;
        let (from, cell, seed) = (self.origin, self.cell, self.seed ^ kind as u32);
        fill_rows(self.cols as usize, &mut self.detour, |z, row| {
            for (x, out) in row.iter_mut().enumerate() {
                let at = from + Vec2::new(x as f32, z as f32) * cell;
                let thicket = fractal(at.x, at.y, period, 2, seed);
                *out = strength * smoothstep(-0.12, 0.25, thicket);
            }
        });
    }

    fn nearest_trodden(&self, to: IVec2) -> Option<IVec2> {
        (0..self.rows)
            .flat_map(|z| (0..self.cols).map(move |x| IVec2::new(x, z)))
            .filter(|&p| self.first[self.at(p)].is_some())
            .min_by_key(|&p| (p - to).length_squared())
    }

    /// Note a path here and keep later lines some metres away.
    fn crowd(&mut self, p: IVec2) {
        let reach = self.crowd_reach();
        let top = IVec2::new(self.cols - 1, self.rows - 1);
        let (low, high) = ((p - reach).max(IVec2::ZERO), (p + reach).min(top));
        for z in low.y..=high.y {
            let row = (z * self.cols) as usize;
            self.crowded[row + low.x as usize..=row + high.x as usize].fill(true);
        }
    }

    fn crowd_reach(&self) -> i32 {
        ((6.0 / self.cell).ceil() as i32).min(self.cols.max(self.rows))
    }

    fn window(&self, from: IVec2, to: IVec2) -> (IVec2, IVec2) {
        let span = (to - from).abs().max_element();
        let margin = IVec2::splat((span * 3 / 4).max(12));
        let low = (from.min(to) - margin).max(IVec2::ZERO);
        let high = (from.max(to) + margin).min(IVec2::new(self.cols - 1, self.rows - 1));
        (low, high)
    }

    /// Parallel searches may neither observe nor change each other's trail
    /// use. Schedule each leg after every earlier overlapping search window.
    /// Rounding outward can only put independent legs into separate batches.
    fn batches(&self, legs: &[[IVec2; 2]], joined: usize) -> Vec<Vec<usize>> {
        const BLOCK: i32 = 8;
        let stride = ((self.cols + BLOCK - 1) / BLOCK) as usize;
        let mut depth = vec![0usize; stride * ((self.rows + BLOCK - 1) / BLOCK) as usize];
        let mut batches = Vec::<Vec<usize>>::new();
        let top = IVec2::new(self.cols - 1, self.rows - 1);
        for (n, &[from, to]) in legs.iter().enumerate() {
            let (low, high) = self.window(from, to);
            // Only an independent downhill run reads the six-metre band
            // left by previous tracks and bike trails.
            let reach = if n >= joined { self.crowd_reach() } else { 0 };
            let a = (low - reach).max(IVec2::ZERO) / BLOCK;
            let b = (high + reach).min(top) / BLOCK;
            let mut batch = 0;
            for y in a.y..=b.y {
                let row = y as usize * stride;
                for &v in &depth[row + a.x as usize..=row + b.x as usize] {
                    batch = batch.max(v);
                }
            }
            if batch == batches.len() {
                batches.push(Vec::new());
            }
            batches[batch].push(n);
            let (a, b) = (low / BLOCK, high / BLOCK);
            for y in a.y..=b.y {
                let row = y as usize * stride;
                depth[row + a.x as usize..=row + b.x as usize].fill(batch + 1);
            }
        }
        batches
    }

    /// Cheapest way for this traffic, or nothing if there is no sane one.
    /// With `own_line` it avoids other paths instead of joining them.
    fn search(&self, kind: PathKind, own_line: bool, from: IVec2, to: IVec2) -> Option<Vec<IVec2>> {
        let t = traits(kind);
        let (low, high) = self.window(from, to);
        let size = high - low + 1;
        let index = |p: IVec2| ((p.y - low.y) * size.x + p.x - low.x) as usize;
        let mut cost = vec![f32::INFINITY; (size.x * size.y) as usize];
        let mut back = vec![u8::MAX; cost.len()];
        let mut heap = BinaryHeap::new();
        const STEPS: [[i32; 2]; 16] = [
            [1, 0],
            [0, 1],
            [-1, 0],
            [0, -1],
            [1, 1],
            [-1, 1],
            [-1, -1],
            [1, -1],
            [2, 1],
            [1, 2],
            [-1, 2],
            [-2, 1],
            [-2, -1],
            [-1, -2],
            [1, -2],
            [2, -1],
        ];
        let steps = STEPS.map(|step| {
            let offset = IVec2::from_array(step);
            let run = offset.as_vec2();
            (offset, run.length() * self.cell, run.normalize())
        });
        let ahead = |p: IVec2| (to - p).as_vec2().length() * self.cell * TRODDEN;
        cost[index(from)] = 0.0;
        // Nonnegative f32 priorities sort by their bits. Break ties with
        // the local index as before. The grid has at most 1601² cells.
        let item =
            |key: f32, i: usize| std::cmp::Reverse((u64::from(key.to_bits()) << 32) | i as u64);
        heap.push(item(ahead(from), index(from)));
        while let Some(std::cmp::Reverse(packed)) = heap.pop() {
            let i = packed as u32 as usize;
            let key = f64::from(f32::from_bits((packed >> 32) as u32));
            let p = low + IVec2::new(i as i32 % size.x, i as i32 / size.x);
            if p == to {
                break;
            }
            if key > f64::from(cost[i] + ahead(p)) + 1e-3 {
                continue;
            }
            let slope = self.slope(p);
            let height = self.height[self.at(p)];
            let here = cost[i];
            for (s, &(step, length, direction)) in steps.iter().enumerate() {
                let q = p + step;
                if q.cmplt(low).any() || q.cmpgt(high).any() {
                    continue;
                }
                let k = index(q);
                // Every step pays at least TRODDEN, including a worn road.
                if here + TRODDEN * length >= cost[k] {
                    continue;
                }
                let j = self.at(q);
                let grade = (self.height[j] - height).abs() / length;
                let across = direction.perp_dot(slope).abs();
                let hard = grade / t.grade;
                let mut each = 1.0
                    + 1.5 * hard * hard
                    + 14.0 * (hard - 1.0).max(0.0)
                    + t.side[0] * across
                    + 25.0 * (across - t.side[1]).max(0.0)
                    + t.water * self.water[j]
                    + self.blocked[j];
                each += self.detour[j];
                let trodden = self.first[j].is_some_and(|k| k <= kind);
                if own_line {
                    each += if self.crowded[j] { 3.0 } else { 0.0 };
                } else if self.road[j] && kind >= PathKind::Animal {
                    each += 1.5;
                } else if trodden || self.road[j] {
                    each *= TRODDEN;
                }
                let reached = here + each.max(TRODDEN) * length;
                if reached < cost[k] {
                    cost[k] = reached;
                    back[k] = s as u8;
                    heap.push(item(reached + ahead(q), k));
                }
            }
        }
        let straight = (to - from).as_vec2().length() * self.cell;
        if cost[index(to)] > straight * 20.0 {
            return None;
        }
        let mut line = vec![to];
        let mut p = to;
        while p != from {
            p -= IVec2::from_array(STEPS[back[index(p)] as usize]);
            line.push(p);
        }
        line.reverse();
        Some(line)
    }
}

/// Find the lines of the whole network. Runs that share a line are kept once.
fn plan_paths<F: Fn() -> bool + Sync + ?Sized>(
    plan: &mut Plan,
    network: &PathNetwork,
    routes: &[FormedRoute],
    wanted: &F,
) -> Option<Vec<Line>> {
    let mut lines = Vec::new();
    let pins: Vec<IVec2> = network
        .places
        .iter()
        .map(|&[x, z]| plan.cell_of(Vec2::new(x, z)))
        .collect();
    let amounts = [
        network.tracks,
        network.bikes,
        network.animals,
        network.climbs,
    ];
    let workers = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(8);
    for (kind, amount) in KINDS.into_iter().zip(amounts) {
        if amount <= 0.0 {
            continue;
        }
        wanted().then_some(())?;
        plan.brush(kind);
        let spacing = network.spacing_m * traits(kind).reach / amount.sqrt();
        // Legs after this many are lines of their own.
        let mut joined = usize::MAX;
        let legs = if kind == PathKind::Climb {
            let mut legs = walls(plan, spacing);
            // A spot on a wall that no trail got to is reached by climbing.
            legs.extend(
                pins.iter()
                    .filter(|&&p| plan.first[plan.at(p)].is_none())
                    .filter_map(|&p| Some([plan.nearest_trodden(p)?, p])),
            );
            legs
        } else {
            let mut found = places(plan, kind, spacing, routes);
            if kind == PathKind::Animal {
                found.extend(pins.iter().copied());
            }
            let mut legs = join_places(&found);
            joined = legs.len();
            if kind == PathKind::Bike {
                legs.extend(downhill_runs(plan, &found, spacing));
            }
            legs
        };
        lines.extend(route_legs(
            plan, network, kind, &legs, joined, workers, wanted,
        )?);
    }
    Some(lines)
}

/// A search changes later routes. Use a single group of workers for this
/// kind of traffic. Only the planner updates path usage, between batches.
/// The original leg order sets the seed for each tread, so preserve it.
fn route_legs<F: Fn() -> bool + Sync + ?Sized>(
    plan: &mut Plan,
    network: &PathNetwork,
    kind: PathKind,
    legs: &[[IVec2; 2]],
    joined: usize,
    workers: usize,
    wanted: &F,
) -> Option<Vec<Line>> {
    wanted().then_some(())?;
    let batches = if workers > 1 && legs.len() >= 8 {
        plan.batches(legs, joined)
    } else {
        Vec::new()
    };
    let workers = workers.min(batches.iter().map(Vec::len).max().unwrap_or(1));
    if workers <= 1 {
        let mut lines = Vec::new();
        for (n, &[from, to]) in legs.iter().enumerate() {
            wanted().then_some(())?;
            if let Some(cells) = plan.search(kind, n >= joined, from, to) {
                record_line(plan, network, kind, cells, &mut lines);
            }
        }
        return Some(lines);
    }
    let mut output: Vec<Vec<Line>> = (0..legs.len()).map(|_| Vec::new()).collect();
    // Workers share the plan while searching. The planner takes the write
    // lock after collecting every result and releases it before the next batch.
    let state = std::sync::RwLock::new(plan);
    let search = |part: &[usize]| {
        let plan = state.read().unwrap();
        part.iter()
            .map(|&n| {
                let [from, to] = legs[n];
                plan.search(kind, n >= joined, from, to)
            })
            .collect::<Vec<_>>()
    };
    std::thread::scope(|scope| {
        let mut pool = Vec::new();
        for worker in 1..workers {
            let (send, work) = std::sync::mpsc::channel::<&[usize]>();
            let (done, recv) = std::sync::mpsc::channel();
            let search = &search;
            let thread = std::thread::Builder::new().name(format!("trail-{worker}"));
            if thread
                .spawn_scoped(scope, move || {
                    for part in work {
                        if done.send(search(part)).is_err() {
                            break;
                        }
                    }
                })
                .is_err()
            {
                // The calling thread always participates, even under load.
                break;
            }
            pool.push((send, recv));
        }
        let workers = 1 + pool.len();
        for batch in &batches {
            // Only the planner polls. Finish receiving a dispatched batch
            // before cancelling, then drop the senders and join the workers.
            wanted().then_some(())?;
            let mut chunks = batch.chunks(batch.len().div_ceil(workers));
            let local = chunks.next().unwrap();
            let active = &pool[..chunks.len()];
            for ((send, _), work) in active.iter().zip(chunks) {
                send.send(work).unwrap();
            }
            let mut found = search(local);
            for (_, recv) in active {
                found.extend(recv.recv().unwrap());
            }
            wanted().then_some(())?;
            let mut plan = state.write().unwrap();
            for (&n, cells) in batch.iter().zip(found) {
                if let Some(cells) = cells {
                    record_line(&mut plan, network, kind, cells, &mut output[n]);
                }
            }
        }
        Some(())
    })?;
    Some(output.into_iter().flatten().collect())
}

/// Accept a path and keep each new run once, even when it joins another.
fn record_line(
    plan: &mut Plan,
    network: &PathNetwork,
    kind: PathKind,
    cells: Vec<IVec2>,
    lines: &mut Vec<Line>,
) {
    if network.sea_m.is_some() && cells.iter().any(|&p| plan.blocked[plan.at(p)] >= 60.0) {
        return;
    }
    // A blank wall is no way up for anyone.
    let blank = |&&p: &&IVec2| plan.slope(p).length() > 3.2;
    if cells.iter().filter(blank).count() * 6 > cells.len() {
        return;
    }
    let known: Vec<bool> = cells
        .iter()
        .map(|&p| {
            let i = plan.at(p);
            plan.first[i].is_some() || (plan.road[i] && kind < PathKind::Animal)
        })
        .collect();
    for &p in &cells {
        let i = plan.at(p);
        plan.passes[i] = plan.passes[i].saturating_add(1);
        plan.first[i] = plan.first[i].or(Some(kind));
        if kind <= PathKind::Bike {
            plan.crowd(p);
        }
    }
    let mut k = 0;
    while k < cells.len() {
        if known[k] {
            k += 1;
            continue;
        }
        let start = k;
        while k < cells.len() && !known[k] {
            k += 1;
        }
        if k - start >= 3 {
            // Overlap what is there a little, so the ends run together.
            let run = start.saturating_sub(2)..(k + 2).min(cells.len());
            lines.push(Line {
                kind,
                cells: cells[run].to_vec(),
            });
        }
    }
}

#[cfg_attr(test, derive(Debug, PartialEq))]
struct Line {
    kind: PathKind,
    cells: Vec<IVec2>,
}

/// Places that this traffic heads for: views, water, gentle spots, the roads
/// and the edge of the map.
fn places(plan: &Plan, kind: PathKind, spacing: f32, routes: &[FormedRoute]) -> Vec<IVec2> {
    let step = (spacing / plan.cell).max(4.0);
    let (across, down) = (
        (plan.cols as f32 / step).ceil().max(1.0) as i32,
        (plan.rows as f32 / step).ceil().max(1.0) as i32,
    );
    let seed = plan.seed ^ (kind as u32 + 1).wrapping_mul(0x9E37_79B1);
    let top = IVec2::new(plan.cols - 1, plan.rows - 1);
    let mut found = Vec::new();
    for z in 0..down {
        for x in 0..across {
            let taste = hash2_unit(x, z, seed ^ 5);
            let mut best = (f32::INFINITY, IVec2::ZERO);
            for n in 0..14 {
                let jitter = |m: i32| hash2_unit(x * 31 + n, z * 17 + m, seed);
                let mut p = (Vec2::new(x as f32 + jitter(1), z as f32 + jitter(2)) * step)
                    .as_ivec2()
                    .min(top);
                // Paths leave the map as well as crossing it.
                if taste > 0.5 && kind != PathKind::Animal {
                    if x == 0 {
                        p.x = 0;
                    } else if x == across - 1 {
                        p.x = top.x;
                    } else if z == 0 {
                        p.y = 0;
                    } else if z == down - 1 {
                        p.y = top.y;
                    }
                }
                let slope = plan.slope(p).length();
                let height = plan.height[plan.at(p)];
                let limit = traits(kind).side[1];
                let score = 6.0 * (slope - limit * 0.7).max(0.0)
                    + match kind {
                        PathKind::Animal => (slope - 0.2 - 0.8 * taste).abs(),
                        _ => slope + (taste - 0.5) * height * 3.0 / spacing,
                    }
                    + 2.0 * plan.water[plan.at(p)];
                if score < best.0 && plan.blocked[plan.at(p)] < 60.0 {
                    best = (score, p);
                }
            }
            if best.0.is_finite() && plan.slope(best.1).length() < traits(kind).side[1] {
                found.push(best.1);
            }
        }
    }
    if kind < PathKind::Animal {
        for route in routes {
            let every = (spacing * 1.4).max(8.0) as usize;
            found.extend(
                route
                    .stations
                    .iter()
                    .skip(every / 2)
                    .step_by(every)
                    .map(|s| plan.cell_of(Vec2::new(s.center.x, s.center.z))),
            );
        }
    }
    found
}

/// Join each place to the neighbours that no third place lies between.
fn join_places(places: &[IVec2]) -> Vec<[IVec2; 2]> {
    let apart = |a: IVec2, b: IVec2| (a - b).as_vec2().length();
    let mut legs = Vec::new();
    for (i, &a) in places.iter().enumerate() {
        for &b in &places[i + 1..] {
            let length = apart(a, b);
            if length < 3.0
                || places
                    .iter()
                    .any(|&c| c != a && c != b && apart(a, c) < length && apart(c, b) < length)
            {
                continue;
            }
            legs.push((length, [a, b]));
        }
    }
    legs.sort_by(|a, b| a.0.total_cmp(&b.0));
    legs.into_iter().map(|l| l.1).collect()
}

/// From each place, a ride to the spot a few places away that drops the most.
fn downhill_runs(plan: &Plan, places: &[IVec2], spacing: f32) -> Vec<[IVec2; 2]> {
    let height = |p: IVec2| plan.height[plan.at(p)];
    places
        .iter()
        .filter_map(|&from| {
            places
                .iter()
                .map(|&to| {
                    let run = (to - from).as_vec2().length() * plan.cell;
                    (run, (height(from) - height(to)) / run.max(1.0), to)
                })
                .filter(|(run, drop, _)| {
                    (spacing * 1.3..spacing * 2.8).contains(run) && *drop > 0.0
                })
                .max_by(|a, b| {
                    a.1.min(0.15)
                        .total_cmp(&b.1.min(0.15))
                        .then(a.0.total_cmp(&b.0))
                })
                .map(|(_, _, to)| [from, to])
        })
        .collect()
}

/// Foot and top of the steepest wall in each part of the map.
fn walls(plan: &Plan, spacing: f32) -> Vec<[IVec2; 2]> {
    let step = (spacing / plan.cell).max(4.0) as i32;
    let seed = plan.seed ^ 0xC11B;
    let top = IVec2::new(plan.cols - 1, plan.rows - 1);
    let mut legs = Vec::new();
    for z in 0..plan.rows / step {
        for x in 0..plan.cols / step {
            let steepest = (0..40)
                .map(|n| {
                    let spot = Vec2::new(
                        hash2_unit(x * 41 + n, z, seed),
                        hash2_unit(x, z * 43 + n, seed ^ 1),
                    );
                    (IVec2::new(x, z) * step + (spot * step as f32).as_ivec2()).min(top)
                })
                .max_by(|&a, &b| {
                    plan.slope(a)
                        .length_squared()
                        .total_cmp(&plan.slope(b).length_squared())
                })
                .unwrap_or(IVec2::ZERO);
            if plan.slope(steepest).length() < 1.0 {
                continue;
            }
            // Walk straight down and straight up until the ground lets go.
            let walk = |sign: f32| {
                let mut at = steepest.as_vec2();
                for _ in 0..step * 2 {
                    let p = at.round().as_ivec2();
                    if p.cmplt(IVec2::ONE).any() || p.cmpge(top).any() {
                        return None;
                    }
                    let slope = plan.slope(p);
                    if slope.length() < 0.6 {
                        return Some(p);
                    }
                    at += slope.normalize() * sign;
                }
                None
            };
            if let (Some(foot), Some(head)) = (walk(-1.0), walk(1.0))
                && plan.height[plan.at(head)] - plan.height[plan.at(foot)] > 4.0
            {
                legs.push([foot, head]);
            }
        }
    }
    legs
}

/// Plan the network on the formed land, then wear it in.
pub(super) fn wear_paths<F: Fn() -> bool + Sync + ?Sized>(
    land: &mut CarveOutput,
    formed: &mut Formed,
    routes: &[FormedRoute],
    network: &PathNetwork,
    wanted: &F,
) -> Option<Vec<LandPath>> {
    wanted().then_some(())?;
    let seed = fold_seed_u64(network.seed) ^ 0x7A11_5EED;
    let extent = land.height.world_extent();
    let cell = land
        .height
        .cell_size
        .max(network.spacing_m / 55.0)
        .max(extent.max_element() / 1600.0);
    let (cols, rows) = ((extent.x / cell) as i32 + 1, (extent.y / cell) as i32 + 1);
    let lines = {
        let mut plan = Plan::new(land.height.bounds_min, cols, rows, cell, seed);
        for z in 0..rows {
            for x in 0..cols {
                let p = plan.world(IVec2::new(x, z));
                let uv = (p - land.height.bounds_min) / extent;
                plan.height.push(land.height.sample_bilinear(p));
                plan.water.push(land.channel.sample_bilinear_uv(uv.x, uv.y));
            }
        }
        for &[x, z, radius] in &network.obstacles {
            let centre = Vec2::new(x, z);
            let reach = radius + 0.6;
            let low = plan.cell_of(centre - reach);
            let high = plan.cell_of(centre + reach);
            for z in low.y..=high.y {
                for x in low.x..=high.x {
                    let p = IVec2::new(x, z);
                    if plan.world(p).distance(centre) < reach {
                        let i = plan.at(p);
                        plan.blocked[i] = 60.0;
                    }
                }
            }
        }
        if let Some(sea) = network.sea_m {
            for (blocked, height) in plan.blocked.iter_mut().zip(&plan.height) {
                if *height < sea + 0.8 {
                    *blocked = 60.0;
                }
            }
        }
        for s in routes.iter().flat_map(|r| &r.stations) {
            let i = plan.at(plan.cell_of(Vec2::new(s.center.x, s.center.z)));
            plan.road[i] = true;
        }
        let lines = plan_paths(&mut plan, network, routes, wanted)?;
        wanted().then_some(())?;
        lines
            .into_iter()
            .map(|line| {
                let passes = line
                    .cells
                    .iter()
                    .map(|&p| f32::from(plan.passes[plan.at(p)]))
                    .collect::<Vec<_>>();
                let points = line.cells.iter().map(|&p| plan.world(p)).collect();
                (line.kind, points, passes)
            })
            .collect::<Vec<(PathKind, Vec<Vec2>, Vec<f32>)>>()
    };
    if network.shelves > 0.0 {
        wanted().then_some(())?;
        shelve_walls(land, formed, network, seed);
    }
    let mut paths = Vec::new();
    for (n, (kind, points, passes)) in lines.into_iter().enumerate() {
        wanted().then_some(())?;
        let seed = seed ^ (n as u32 + 1).wrapping_mul(0x9E37_79B1);
        if let Some(mut path) = lay_path(&land.height, kind, &points, &passes, network, seed) {
            tread(land, formed, &mut path, seed);
            paths.push(path);
        }
    }
    Some(paths)
}

/// Round the line, sample the ground under it and settle its grade.
fn lay_path(
    height: &HeightField,
    kind: PathKind,
    points: &[Vec2],
    passes: &[f32],
    network: &PathNetwork,
    seed: u32,
) -> Option<LandPath> {
    let t = traits(kind);
    let mut line = resample(points, 1.6);
    for _ in 0..t.round[0] {
        let before = line.clone();
        for i in 1..before.len().saturating_sub(1) {
            line[i] = before[i] * 0.5 + (before[i - 1] + before[i + 1]) * 0.25;
        }
    }
    let line = resample(&line, 1.0);
    let last = line.len() - 1;
    if last < 4 {
        return None;
    }
    let ground: Vec<f32> = line.iter().map(|&p| height.sample_bilinear(p)).collect();
    let mut level = ground.clone();
    let rounds = t.round[1].max((height.cell_size * 1.5) as usize * t.round[1].min(1));
    for _ in 0..rounds * 2 {
        let before = level.clone();
        for i in 1..last {
            level[i] = before[i] * 0.4 + (before[i - 1] + before[i + 1]) * 0.3;
        }
    }
    let mut along = 0.0;
    let mut stations: Vec<RouteStation> = Vec::with_capacity(line.len());
    for i in 0..=last {
        let (a, b) = (line[i.saturating_sub(1)], line[(i + 1).min(last)]);
        let tangent = (b - a).normalize_or(Vec2::X);
        if i > 0 {
            along += line[i].distance(line[i - 1]);
        }
        let turn = if i > 0 && i < last {
            let (u, v) = (line[i] - a, b - line[i]);
            u.angle_to(v) / u.length().max(0.2)
        } else {
            0.0
        };
        let run = a.distance(b).max(0.1);
        let used = passes[i * (passes.len() - 1) / last];
        // Now and then a faint trail almost disappears.
        let patchy = fractal(along, 0.0, 19.0, 2, seed ^ 3);
        let wear = match kind {
            PathKind::Track => 0.9,
            PathKind::Bike => 0.95 + 0.2 * patchy,
            PathKind::Animal => 0.26 + 0.13 * used + 0.5 * patchy,
            PathKind::Climb => 0.45 + 0.3 * patchy,
        };
        stations.push(RouteStation {
            center: Vec3::new(line[i].x, level[i], line[i].y),
            tangent,
            along_m: along,
            grade: (level[(i + 1).min(last)] - level[i.saturating_sub(1)]) / run,
            bank: 0.0,
            curvature: turn,
            half_width_m: t.half_width * network.width,
            cut_m: ground[i] - level[i],
            upslope_m2: [0.0; 2],
            ditch_m2: [0.0; 2],
            bridge: false,
            wear: wear.clamp(0.08, 1.0),
        });
    }
    let jumps = match network.jumps {
        Some(jump) if kind == PathKind::Bike && last > 30 => place_jumps(&mut stations, &jump),
        _ => Vec::new(),
    };
    Some(LandPath {
        kind,
        half_width_m: t.half_width * network.width,
        length_m: stations[last].along_m,
        stations,
        jumps,
        ledges: Vec::new(),
    })
}

/// Break every wall into small shelves, some of them missing, that rise and dip
/// along it. They are only cut in, so nothing hangs off the wall.
fn shelve_walls(land: &mut CarveOutput, formed: &mut Formed, network: &PathNetwork, seed: u32) {
    let ground = land.height.clone();
    let (cols, cell) = (ground.width as usize, ground.cell_size);
    // Height from one shelf to the next: a hop, or what the grid can hold.
    let rise = (9.0 * cell).max(2.2);
    let reach = cell.max(0.8);
    let missing = 0.30 - 0.60 * network.shelves.clamp(0.0, 1.0);
    let sea = network.sea_m.unwrap_or(f32::MIN);
    let mut cut = vec![[0.0_f32; 2]; ground.data.len()];
    fill_rows(cols, &mut cut, |z, row| {
        for (x, out) in row.iter_mut().enumerate() {
            let i = z * cols + x;
            if ground.data[i] < sea {
                continue;
            }
            let at = ground.cell_world_pos(x as u32, z as u32);
            let h = |dx, dz| ground.sample_bilinear(at + Vec2::new(dx, dz));
            let slope = Vec2::new(
                h(reach, 0.0) - h(-reach, 0.0),
                h(0.0, reach) - h(0.0, -reach),
            )
            .length()
                / (2.0 * reach);
            let water = land.channel.get_f32(x as u32, z as u32);
            let wall = smoothstep(0.7, 1.05, slope)
                * (1.0 - smoothstep(6.0, 10.0, slope))
                * (1.0 - formed.footprint[i])
                * (1.0 - smoothstep(0.5, 0.95, water));
            if wall <= 0.0 {
                continue;
            }
            let sway = 1.6 * fractal(at.x, at.y, rise * 8.0, 2, seed ^ 0x5E1F);
            let step = ground.data[i] / rise + sway;
            // Uneven from one shelf to the next.
            let step = step + 0.2 * libm::sinf(step * 2.3);
            let (level, up) = (step.floor(), step - step.floor());
            let own = level * 37.0;
            let there = fractal(at.x + own, at.y - own, rise * 4.5, 2, seed ^ 0x1ED6);
            let there = wall * smoothstep(missing - 0.06, missing + 0.10, there);
            // Flat for most of the way up, then a short steep face.
            let flat = 0.68;
            let shape = if up < flat {
                0.12 * up
            } else {
                0.12 * flat + (up - flat) / (1.0 - flat) * (1.0 - 0.12 * flat)
            };
            let rough = 0.06 * rise * fractal(at.x, at.y, rise * 0.7, 2, seed ^ 0x90A7);
            let depth = ((up - shape) * rise + rough).max(0.0) * there;
            let floor = smoothstep(0.02, 0.12, up) * (1.0 - smoothstep(flat - 0.1, flat, up));
            *out = [depth, 0.5 * there * floor];
        }
    });
    for (i, [depth, dust]) in cut.into_iter().enumerate() {
        let level = land.height.data[i] - depth;
        land.height.data[i] = level;
        land.rock.data[i] = land.rock.data[i].min(level);
        formed.fill[i] = formed.fill[i].min(level - land.rock.data[i]);
        formed.trodden[i] = formed.trodden[i].max(dust);
    }
}

/// Bench the path into the slope: cut on the uphill side, packed out below.
fn tread(land: &mut CarveOutput, formed: &mut Formed, path: &mut LandPath, seed: u32) {
    let cell = land.height.cell_size;
    let (cols, rows) = (land.height.width as i32, land.height.height as i32);
    let kind = path.kind;
    let half = path.half_width_m.max(cell * 0.6);
    // On a coarse grid a narrow path has to be drawn wide, so it is drawn fainter.
    let share = libm::sqrtf(path.half_width_m / half);
    let last = path.stations.len() - 1;
    // Slope across the path, rising toward the positive side.
    let across: Vec<f32> = path
        .stations
        .iter()
        .map(|s| {
            let at = Vec2::new(s.center.x, s.center.z);
            let out = s.tangent.perp() * (half + 1.0).max(cell);
            (land.height.sample_bilinear(at + out) - land.height.sample_bilinear(at - out))
                / (2.0 * out.length())
        })
        .collect();
    if kind == PathKind::Climb {
        path.ledges = footholds(path, &across, half, seed);
    }

    // Mounds stand on ground that is close to level from side to side.
    path.jumps.retain(|j| {
        path.stations
            .iter()
            .zip(&across)
            .filter(|(s, _)| (j.start_m..j.end_m).contains(&s.along_m))
            .all(|(_, slope)| slope.abs() < 0.28)
    });

    let mut near: BTreeMap<usize, (f32, usize, f32, f32)> = BTreeMap::new();
    for (k, steep) in across[..last].iter().map(|s| s.abs()).enumerate() {
        let (a, b) = (&path.stations[k], &path.stations[k + 1]);
        let (from, to) = (
            Vec2::new(a.center.x, a.center.z),
            Vec2::new(b.center.x, b.center.z),
        );
        let reach = half * 2.0 + 1.6 + half * steep.min(2.0) * 1.5;
        let low = land.height.world_to_grid(from.min(to) - reach);
        let high = land.height.world_to_grid(from.max(to) + reach);
        let line = to - from;
        for z in (low.y.ceil() as i32).max(0)..=(high.y.floor() as i32).min(rows - 1) {
            for x in (low.x.ceil() as i32).max(0)..=(high.x.floor() as i32).min(cols - 1) {
                let at = land.height.cell_world_pos(x as u32, z as u32);
                let t = ((at - from).dot(line) / line.length_squared().max(1e-6)).clamp(0.0, 1.0);
                let off = at - (from + line * t);
                let away = off.length();
                if away > reach {
                    continue;
                }
                let lateral = away * off.dot(a.tangent.perp()).signum();
                let entry =
                    near.entry((z * cols + x) as usize)
                        .or_insert((f32::INFINITY, 0, 0.0, 0.0));
                if away < entry.0 {
                    *entry = (away, k, t, lateral);
                }
            }
        }
    }

    let profile = BmxTrailProfile {
        spacing_m: 10.0,
        roller_height_m: 0.24,
        dip_depth_m: 0.10,
        berm_height_m: 0.30,
    };
    for (i, (_, k, t, lateral)) in near {
        let (a, b) = (&path.stations[k], &path.stations[k + 1]);
        let mix = |x: f32, y: f32| x + (y - x) * t;
        let along = mix(a.along_m, b.along_m);
        let slope = mix(across[k], across[k + 1]);
        let steep = slope.abs();
        let world = land
            .height
            .cell_world_pos((i as i32 % cols) as u32, (i as i32 / cols) as u32);
        let ends = smoothstep(0.0, 2.0, along.min(path.length_m - along));
        // Streams wash a path away, except for a few prints on the bar.
        let water = land
            .channel
            .get_f32(i as u32 % cols as u32, i as u32 / cols as u32);
        let free = (1.0 - formed.footprint[i]) * (1.0 - 0.8 * smoothstep(0.5, 0.95, water));
        // Someone went here before and made it wider.
        let settled = formed.trodden[i] > 0.55 && kind >= PathKind::Animal;
        if free <= 0.01 || settled {
            continue;
        }
        let jump = path
            .jumps
            .iter()
            .map(|j| (j.weight(along), j.rise_m(along)))
            .fold((0.0_f32, 0.0_f32), |a, b| (a.0.max(b.0), a.1.max(b.1)));
        let fray = fractal(world.x, world.y, 2.8, 2, seed) * half * 0.35;
        let mut wide = (half + fray) * (1.0 + 0.7 * jump.0);
        // On a steep slope the whole tread is cut into firm ground.
        let shift = slope.signum() * wide * 0.8 * smoothstep(0.35, 0.9, steep);
        let x = lateral - shift;
        let held = x.clamp(-wide, wide);
        let mut level = mix(a.center.y, b.center.y);
        let mut packed = 0.6;
        match kind {
            PathKind::Track => {
                let worn = wear(WearAt {
                    along_m: along,
                    lateral_m: held,
                    half_width_m: wide,
                    grade: a.grade,
                    rough: 1.0,
                    seed,
                    cell_m: cell,
                });
                // A track leans with the hill it crosses.
                level += worn.relief_m + held * slope.clamp(-0.14, 0.14);
                packed = worn.packed;
                if x.abs() < wide {
                    formed.washed[i] = formed.washed[i].max(worn.washed * free);
                }
            }
            PathKind::Bike => {
                let ride = profile.relief_m(
                    BmxSection {
                        station_m: along,
                        length_m: path.length_m,
                        lateral_m: held,
                        half_width_m: wide,
                        curvature: mix(a.curvature, b.curvature),
                        grade: a.grade,
                    },
                    seed,
                );
                let hollow = 0.10 * (1.0 - (held / wide) * (held / wide)) * (1.0 - jump.0);
                level += ride * (1.0 - jump.0) + jump.1 - hollow
                    + 0.10 * fractal(world.x, world.y, 1.7, 2, seed ^ 7)
                    + held * slope.clamp(-0.08, 0.08);
                packed = 1.0;
            }
            PathKind::Animal => {
                level -= 0.07 * a.wear * (1.0 - (held / wide) * (held / wide));
                level += held * slope.clamp(-0.12, 0.12);
            }
            PathKind::Climb => {
                if steep > 0.75 {
                    let Some((gap, ledge)) = path
                        .ledges
                        .iter()
                        .map(|l| ((along - l.along_m).abs() - l.length_m * 0.5, l))
                        .min_by(|a, b| a.0.total_cmp(&b.0))
                    else {
                        continue;
                    };
                    // A little narrower at both ends, where the next ledge is a hop away.
                    wide = ledge.width_m * (0.5 - 0.08 * smoothstep(-0.7, 0.1, gap));
                    // A ledge climbs less than the way does; the hop makes up the rest.
                    level = ledge.center.y
                        + 0.55 * (level - ledge.center.y)
                        + 0.12 * fractal(world.x, world.y, 0.9, 2, seed);
                }
            }
        }
        let off = (x.abs() - wide).max(0.0);
        let level = bench(land.height.data[i], level, off, steep);
        apply(land, formed, i, level, free * ends, kind);
        let cover = 1.0 - smoothstep(wide * 0.55, wide * 1.15 + cell * 0.3, x.abs());
        let use_here = mix(a.wear, b.wear) * share * free;
        // A thin fringe tells plants that something passes close by.
        let fringe = 0.05 * (1.0 - smoothstep(wide, wide + 0.9, x.abs()));
        formed.trodden[i] = formed.trodden[i].max((use_here * cover).max(fringe * free));
        formed.compaction[i] = formed.compaction[i].max(packed * use_here * cover);
    }
}

/// Ground beside a tread `off` metres away: a cut above it, a bank below it.
fn bench(ground: f32, level: f32, off: f32, steep: f32) -> f32 {
    let (cut, fill) = ((1.1_f32).max(1.7 * steep), (0.62_f32).max(2.0 * steep));
    ground.min(level + off * cut).max(level - off * fill)
}

fn apply(
    land: &mut CarveOutput,
    formed: &mut Formed,
    i: usize,
    level: f32,
    share: f32,
    kind: PathKind,
) {
    let ground = land.height.data[i];
    // Steep walls hold no fill, only a stone or two under the outer edge.
    let level = match kind {
        PathKind::Animal => level.min(ground + 0.45),
        PathKind::Climb => level.min(ground + 0.25),
        _ => level,
    };
    let level = ground + (level - ground) * share;
    land.height.data[i] = level;
    if kind == PathKind::Climb {
        land.rock.data[i] = level;
    } else {
        land.rock.data[i] = land.rock.data[i].min(level);
    }
    formed.fill[i] = (formed.fill[i] + level - ground).clamp(0.0, level - land.rock.data[i]);
}

/// Small shelves a hop apart wherever the climb crosses a wall.
fn footholds(path: &LandPath, across: &[f32], half: f32, seed: u32) -> Vec<Ledge> {
    let last = path.stations.len() - 1;
    let mut ledges = Vec::new();
    let (mut along, mut n) = (0.5, 0);
    while along < path.length_m {
        let chance = |m: i32| hash2_unit(n, m, seed ^ 0x1ED6);
        let length = (LEDGE_M * (0.6 + 0.9 * chance(1))).max(half * 2.0);
        let middle = along + length * 0.5;
        let k = ((middle / path.length_m * last as f32) as usize).min(last - 1);
        if middle < path.length_m && across[k].abs() > 0.75 {
            let (a, b) = (&path.stations[k], &path.stations[k + 1]);
            let t = ((middle - a.along_m) / (b.along_m - a.along_m).max(1e-3)).clamp(0.0, 1.0);
            ledges.push(Ledge {
                center: a.center.lerp(b.center, t),
                along_m: middle,
                length_m: length,
                width_m: half * (1.4 + 1.0 * chance(2)),
            });
        }
        along += length + HOP_M * (0.7 + 0.6 * chance(3));
        n += 1;
    }
    ledges
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::landform::{RouteCarveConfig, RouteCarveOutput, carve_with_routes};

    #[test]
    fn disjoint_searches_still_respect_the_crowding_band() {
        let plan = Plan::new(Vec2::ZERO, 175, 40, 0.5, 9);
        let leg = |x| [IVec2::new(x, 20), IVec2::new(x + 7, 20)];
        let legs = [leg(20), leg(54), leg(135)];
        // The first two search windows are separate, but the bike's
        // six-metre avoidance band reaches into the neighbouring window.
        assert_eq!(plan.batches(&legs, 3), vec![vec![0, 1, 2]]);
        assert_eq!(plan.batches(&legs, 1), vec![vec![0, 2], vec![1]]);
    }

    #[test]
    fn cancelling_trail_batches_joins_workers_without_publishing_partial_paths() {
        use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

        let mut plan = Plan::new(Vec2::ZERO, 240, 48, 1.0, 73);
        plan.height.resize(240 * 48, 0.0);
        plan.water.resize(240 * 48, 0.0);
        plan.brush(PathKind::Track);
        let legs: Vec<_> = (0..12)
            .map(|n| {
                let start = IVec2::new(12 + 60 * (n % 4), 24);
                [start, start + IVec2::new(10, 0)]
            })
            .collect();
        // Four disjoint windows repeated three times. Cancel on return
        // from the second batch, before its traffic is recorded.
        assert_eq!(plan.batches(&legs, legs.len()).len(), 3);
        let polls = AtomicUsize::new(0);
        let result = route_legs(
            &mut plan,
            &PathNetwork::default(),
            PathKind::Track,
            &legs,
            legs.len(),
            4,
            &|| polls.fetch_add(1, Relaxed) < 4,
        );
        assert!(result.is_none());
        assert_eq!(polls.load(Relaxed), 5);
        for [start, _] in &legs[..4] {
            assert_eq!(plan.passes[plan.at(*start)], 1);
        }
    }

    #[test]
    fn independent_trail_searches_reproduce_serial_paths_and_traffic() {
        let fresh = || {
            let mut plan = Plan::new(Vec2::ZERO, 255, 130, 1.0, 73);
            for z in 0..plan.rows {
                for x in 0..plan.cols {
                    let i = plan.at(IVec2::new(x, z));
                    plan.height.push(((31 * x + 17 * z) % 11) as f32 * 0.02);
                    plan.water.push(if z == 23 { 0.6 } else { 0.0 });
                    plan.blocked[i] = if x == 76 && z < 40 { 60.0 } else { 0.0 };
                    plan.road[i] = z == 77;
                }
            }
            plan
        };
        let (mut serial, mut parallel) = (fresh(), fresh());
        let network = PathNetwork {
            sea_m: Some(0.0),
            ..Default::default()
        };
        let legs = (0..48)
            .map(|n| {
                let start = IVec2::new((n % 5) * 49, (n % 3) * 40);
                [start, start + IVec2::new(15 + n % 11, 19 - n % 14)]
            })
            .collect::<Vec<_>>();
        assert!(parallel.batches(&legs, 24).iter().any(|b| b.len() >= 3));
        for kind in KINDS {
            serial.brush(kind);
            parallel.brush(kind);
            let joined = if kind == PathKind::Bike {
                24
            } else {
                legs.len()
            };
            let a = route_legs(&mut serial, &network, kind, &legs, joined, 1, &|| true).unwrap();
            let b = route_legs(&mut parallel, &network, kind, &legs, joined, 4, &|| true).unwrap();
            assert_eq!(a, b);
            assert_eq!(serial.passes, parallel.passes);
            assert_eq!(serial.first, parallel.first);
            assert_eq!(serial.crowded, parallel.crowded);
        }
        assert!(serial.passes.iter().any(|&n| n > 1));
    }

    /// Two shelves with a 58 degree wall between them and swells on both.
    fn wall() -> HeightField {
        let mut land = HeightField::new(300, 300, Vec2::ZERO, 0.5).unwrap();
        for z in 0..300 {
            for x in 0..300 {
                let p = land.cell_world_pos(x, z);
                let edge = 75.0 + 6.0 * libm::sinf(p.y * 0.07);
                let rise = ((p.x - edge) * 1.6).clamp(0.0, 18.0);
                land.set(x, z, 40.0 + rise + 2.0 * fractal(p.x, p.y, 40.0, 3, 5));
            }
        }
        land
    }

    fn form(paths: PathNetwork) -> RouteCarveOutput {
        let config = RouteCarveConfig {
            paths: Some(paths),
            ..Default::default()
        };
        carve_with_routes(&wall(), &config).unwrap()
    }

    fn only(kind: PathKind) -> PathNetwork {
        let amount = |k| if k == kind { 1.0 } else { 0.0 };
        PathNetwork {
            spacing_m: 45.0,
            tracks: amount(PathKind::Track),
            bikes: amount(PathKind::Bike),
            animals: amount(PathKind::Animal),
            climbs: amount(PathKind::Climb),
            shelves: 0.0,
            ..Default::default()
        }
    }

    #[test]
    fn every_kind_of_path_is_found_and_the_result_repeats() {
        let network = PathNetwork {
            spacing_m: 45.0,
            ..Default::default()
        };
        let formed = form(network.clone());
        for kind in KINDS {
            let length: f32 = formed
                .paths
                .iter()
                .filter(|p| p.kind == kind)
                .map(|p| p.length_m)
                .sum();
            assert!(length > 25.0, "{kind:?} {length}");
        }
        assert!(formed.land.height.data.iter().all(|h| h.is_finite()));
        assert_eq!(formed, form(network));
    }

    #[test]
    fn a_climb_has_ledges_a_hop_apart_up_the_wall() {
        let formed = form(only(PathKind::Climb));
        let climb = formed
            .paths
            .iter()
            .max_by_key(|p| p.ledges.len())
            .expect("a climb");
        assert!(climb.ledges.len() >= 4, "{} ledges", climb.ledges.len());
        for pair in climb.ledges.windows(2) {
            let ends = 0.5 * (pair[0].length_m + pair[1].length_m);
            let apart = pair[1].along_m - pair[0].along_m - ends;
            if apart < 1.5 {
                let rise = (pair[1].center.y - pair[0].center.y).abs();
                assert!(rise < 2.4, "{rise} m from one ledge to the next");
            }
        }
    }

    #[test]
    fn shelves_all_over_a_wall_are_cut_in_and_leave_the_flats_alone() {
        let network = |shelves| PathNetwork {
            tracks: 0.0,
            bikes: 0.0,
            animals: 0.0,
            climbs: 0.0,
            shelves,
            ..Default::default()
        };
        let (bare, broken) = (
            form(network(0.0)).land.height,
            form(network(0.7)).land.height,
        );
        let at = |land: &HeightField, x: u32, z: u32| land.data[(z * land.width + x) as usize];
        let (mut wall, mut stands) = (0, [0, 0]);
        for z in 2..298 {
            for x in 2..298 {
                let slope = |land: &HeightField, d: u32| {
                    let run = 2.0 * d as f32 * land.cell_size;
                    Vec2::new(
                        at(land, x + d, z) - at(land, x - d, z),
                        at(land, x, z + d) - at(land, x, z - d),
                    )
                    .length()
                        / run
                };
                assert!(at(&broken, x, z) <= at(&bare, x, z) + 1e-3);
                let steep = slope(&bare, 2);
                if steep > 1.2 {
                    wall += 1;
                    stands[0] += usize::from(slope(&bare, 1) < 0.8);
                    stands[1] += usize::from(slope(&broken, 1) < 0.8);
                } else if steep < 0.3 {
                    assert!((at(&broken, x, z) - at(&bare, x, z)).abs() < 0.3);
                }
            }
        }
        assert!(wall > 1000);
        assert!(
            stands[1] * 6 > wall && stands[1] > stands[0] * 3,
            "footing on {stands:?} of {wall} wall cells"
        );
    }

    #[test]
    fn animal_trails_go_between_trees_and_reach_the_places_asked_for() {
        let mut network = only(PathKind::Animal);
        for x in 0..14 {
            for z in 0..14 {
                let jitter = |n| 6.0 * hash2_unit(x, z, n);
                network.obstacles.push([
                    x as f32 * 10.5 + jitter(1),
                    z as f32 * 10.5 + jitter(2),
                    0.7,
                ]);
            }
        }
        let cave = Vec2::new(31.0, 117.0);
        network.places.push(cave.to_array());
        let trees = network.obstacles.clone();
        let formed = form(network);
        let (mut close, mut total, mut nearest) = (0, 0, f32::INFINITY);
        for s in formed.paths.iter().flat_map(|p| &p.stations) {
            let at = Vec2::new(s.center.x, s.center.z);
            nearest = nearest.min(at.distance(cave));
            total += 1;
            close += usize::from(
                trees
                    .iter()
                    .any(|t| at.distance(Vec2::new(t[0], t[1])) < t[2]),
            );
        }
        assert!(total > 200 && close * 50 < total, "{close} of {total}");
        assert!(nearest < 3.0, "{nearest} m from the cave");
    }

    #[test]
    fn a_bike_trail_winds_and_stays_rideable() {
        let formed = form(only(PathKind::Bike));
        let (mut length, mut straight, mut steep, mut count) = (0.0, 0.0, 0, 0);
        for path in &formed.paths {
            let ends = path.stations[0].center - path.stations[path.stations.len() - 1].center;
            length += path.length_m;
            straight += ends.length();
            steep += path
                .stations
                .iter()
                .filter(|s| s.grade.abs() > 0.35)
                .count();
            count += path.stations.len();
        }
        assert!(length > straight * 1.06, "{length} m over {straight} m");
        assert!(
            steep * 12 < count,
            "{steep} of {count} metres are too steep"
        );
    }
}
