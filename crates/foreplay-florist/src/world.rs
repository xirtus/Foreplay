// SPDX-License-Identifier: MPL-2.0
//! From a plan to everything that stands on the map.
//!
//! The order is the one of the real world: first the land, then roads, then what is built, and
//! then what grows between it, each making room for those before it. All that did not change since
//! the last time is kept, so while a slider moves only what it touches is worked out again.
//!
//! On a large map things grow only as far around the viewer as one can see them, large ones far
//! and small ones near: see [`Near`]. Wherever one comes from, the same things stand there.

use crate::map::Map;
use bevy_math::{Mat4, Quat, Vec2, Vec3};
use foreplay_bouquet::{
    Area, Areas, Around, Ask, Changes, Family, Ground, Grown, Habits, Kind, LandChange, OnLine, Patch,
    PatchId, Pick, Place, Plan, Rules, Shape, Shelf, Value, Window, apply_edits, fill_in, why,
};
use std::collections::{HashMap, HashSet};
use std::fmt::Write;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Something grown, in the colours that were picked for it.
#[derive(Clone, Debug)]
pub struct Model {
    pub grown: Arc<Grown>,
    /// The picked colour of each of its parts.
    pub dyes: Vec<Option<[f32; 3]>>,
    /// Tells one from another: the same number is the same shape.
    pub shape: u64,
}

/// One thing on the map.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stand {
    pub place: Place,
    /// Index into [`Planted::models`].
    pub model: u32,
}

/// What came of one patch.
#[derive(Clone, Debug, Default)]
pub struct Planted {
    pub id: PatchId,
    pub models: Vec<Model>,
    pub stands: Vec<Stand>,
    /// What could not be grown and why, in words.
    pub trouble: Vec<String>,
    /// Places whose thing is still growing.
    pub waiting: usize,
    /// Only what is near the viewer is here: there is more of it on the map.
    pub partly: bool,
    /// The ground it takes.
    taken: Clear,
}

impl Planted {
    /// Whether it is the very same as the other one.
    fn same(&self, o: &Self) -> bool {
        let model = |a: &Model, b: &Model| Arc::ptr_eq(&a.grown, &b.grown) && a.dyes == b.dyes && a.shape == b.shape;
        (self.id, self.waiting, self.partly) == (o.id, o.waiting, o.partly)
            && self.trouble == o.trouble
            && self.models.len() == o.models.len()
            && self.models.iter().zip(&o.models).all(|(a, b)| model(a, b))
            && self.stands == o.stands
    }
}

/// The map with everything on it.
#[derive(Clone, Debug)]
pub struct World {
    pub map: Arc<Map>,
    /// In the order of the plan.
    pub planted: Vec<Arc<Planted>>,
    /// The ground that means something and shows nothing.
    pub areas: Arc<Areas>,
}

impl World {
    /// Metres from a place to the nearest thing that keeps its ground free, negative inside it.
    /// Things further away than four metres count as endlessly far.
    #[must_use]
    pub fn clear(&self, at: Vec2) -> f32 {
        self.planted.iter().map(|p| p.taken.at(at)).fold(f32::INFINITY, f32::min)
    }

    #[must_use]
    pub fn bare(map: Arc<Map>) -> Self {
        Self { map, planted: Vec::new(), areas: Arc::default() }
    }

    #[must_use]
    pub fn get(&self, id: PatchId) -> Option<&Planted> {
        self.planted.iter().find(|p| p.id == id).map(|p| &**p)
    }

    /// How many things stand on the map.
    #[must_use]
    pub fn count(&self) -> usize {
        self.planted.iter().map(|p| p.stands.len()).sum()
    }

    /// The nearest thing along a line of sight, and how far it is.
    #[must_use]
    pub fn pick(&self, from: Vec3, way: Vec3) -> Option<(PatchId, Place, f32)> {
        let mut best: Option<(PatchId, Place, f32)> = None;
        for p in &self.planted {
            for s in &p.stands {
                let g = &p.models[s.model as usize].grown;
                // a road and a hill are picked by the patch they are
                if s.place.size == 0.0 || g.parts.is_empty() {
                    continue;
                }
                let k = s.place.size;
                // an upright capsule, a little slimmer than the thing
                let r = (g.foot.max(g.reach * 0.32) * k).max(0.05);
                let foot = s.place.at;
                let up = s.place.turn * Vec3::Y;
                let mid = foot + up * g.height * k * 0.5;
                let far = way.dot(mid - from);
                let near = far - g.reach * k;
                if far < 0.0 || (from + way * far).distance_squared(mid) > (g.reach * k).powi(2) || best.is_some_and(|b| near > b.2) {
                    continue;
                }
                let (d, t) = line_gap(from, way, foot, foot + up * (g.height * k - r).max(0.0));
                if d < r && t > 0.0 && best.is_none_or(|b| t < b.2) {
                    best = Some((p.id, s.place, t));
                }
            }
        }
        best
    }

    /// Why nothing of this patch stands here, or that there is room.
    #[must_use]
    pub fn why(&self, plan: &Plan, shelf: &Shelf, id: PatchId, at: Vec2) -> Option<foreplay_bouquet::Why> {
        let patch = plan.get(id)?;
        let habits = habits(patch, shelf)?;
        let before: Vec<&Planted> = order(plan, shelf).into_iter().take_while(|o| *o != id).filter_map(|o| self.get(o)).collect();
        let areas: Vec<&Area> = self.areas.free().filter(|a| a.patch != id).collect();
        let clear = |p: Vec2| free(&areas, before.iter().map(|b| &b.taken), p);
        Some(why(patch, &habits, Around { ground: &*self.map, clear: &clear, others: &plan.patches }, 0, at))
    }
}

/// Metres to the nearest thing that is in the way, or area that has to stay free.
fn free<'a>(areas: &[&Area], things: impl Iterator<Item = &'a Clear>, p: Vec2) -> f32 {
    let areas = areas.iter().map(|a| a.edge(p));
    things.map(|c| c.at(p)).chain(areas).fold(f32::INFINITY, f32::min)
}

/// Smallest distance between a ray and a segment, and how far along the ray it is.
fn line_gap(from: Vec3, way: Vec3, a: Vec3, b: Vec3) -> (f32, f32) {
    let (u, w) = (b - a, a - from);
    let (uu, uw, ud, wd) = (u.length_squared(), u.dot(w), u.dot(way), way.dot(w));
    let bottom = uu - ud * ud;
    let s = if bottom > 1e-6 { ((ud * wd - uw) / bottom).clamp(0.0, 1.0) } else { 0.0 };
    let p = a + u * s;
    let t = way.dot(p - from).max(0.0);
    ((from + way * t).distance(p), t)
}

/// Where the viewer is, so that a large map is grown only around this place.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Near {
    pub at: Vec2,
    /// 1 is the usual: grass near by and trees up to the horizon. 2 is twice as far.
    pub far: f32,
}

impl Near {
    /// The ground moves on in steps of so many metres.
    pub const STEP: f32 = 16.0;

    /// The middle of the step the viewer is in. While it stays the same, so does everything.
    #[must_use]
    pub fn step(&self) -> Vec2 {
        (self.at / Self::STEP).round() * Self::STEP
    }

    /// The ground on which a kind with this sight is grown.
    fn window(self, sight: f32) -> Window {
        // what is seen far has no need to follow every step
        let step = Self::STEP * if sight < 200.0 { 1.0 } else if sight < 1000.0 { 4.0 } else { 16.0 };
        let mid = (self.at / step).round() * step;
        Window { min: mid - sight - step * 0.5, max: mid + sight + step * 0.5 }
    }
}

/// How far a kind is grown around the viewer, in metres. Large things are few and seen from far
/// away; small ones are many and a speck soon.
fn sight(h: &Habits, rules: &Rules) -> f32 {
    // most of them are rather small
    let s = h.spacing * (0.65 * h.size[0] + 0.35 * h.size[1]) * rules.size;
    (130.0 * s * (1.0 + s / 3.0)).max(60.0).min((0.5 * MOST.sqrt() * s).max(40.0))
}

/// Things of one kind around the viewer, at most and about.
const MOST: f32 = 400_000.0;

/// What is asked of the [`Grower`].
#[derive(Clone, Debug)]
pub struct Job {
    pub plan: Plan,
    pub map: Arc<Map>,
    /// The patch whose slider is held: its things may be coarse if that is quicker.
    pub held: Option<PatchId>,
    /// `None` grows everything at once, as for a small map.
    pub near: Option<Near>,
}

type Outcome = Arc<Result<Arc<Grown>, String>>;

struct Filled {
    /// Everything but the drawing itself.
    rest: u64,
    shape: Shape,
    /// The ground it was worked out for, for each pick.
    windows: Vec<Window>,
    /// Where all that comes before it was there already.
    known: Window,
    places: Arc<Vec<Place>>,
}

/// Grows plans, and keeps what it grew.
pub struct Grower {
    shelf: Shelf,
    grown: HashMap<u64, (Outcome, u32)>,
    filled: HashMap<PatchId, Filled>,
    /// The last thing seen in each role: it stands in while the new one grows.
    last: HashMap<(PatchId, u64), Outcome>,
    lands: HashMap<u64, (Arc<Map>, u32)>,
    /// What was handed over last. The same again is the same `Arc`.
    stood: HashMap<PatchId, Arc<Planted>>,
    round: u32,
}

impl std::fmt::Debug for Grower {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Grower").field("grown", &self.grown.len()).finish_non_exhaustive()
    }
}

struct Hashed(DefaultHasher);
impl Write for Hashed {
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        self.0.write(s.as_bytes());
        Ok(())
    }
}
fn hash(v: &dyn std::fmt::Debug) -> u64 {
    let mut h = Hashed(DefaultHasher::new());
    // writing into a hasher cannot fail
    let _ = write!(h, "{v:?}");
    h.0.finish()
}
fn join(a: u64, b: u64) -> u64 {
    let mut h = DefaultHasher::new();
    (a, b).hash(&mut h);
    h.finish()
}

fn habits(patch: &Patch, shelf: &Shelf) -> Option<Vec<Habits>> {
    patch.mix.iter().map(|p| shelf.get(&p.kind).map(|k| p.placed_by(&k.habits(&p.settings)))).collect()
}

/// Whether the kind takes everything that was drawn as one thing: hills, roads, walls.
#[must_use]
pub fn whole(kind: &dyn Kind, habits: &Habits, shape: &Shape) -> bool {
    kind.card().family == Family::Land
        || (habits.on_line == OnLine::Along && matches!(shape, Shape::Line { .. }))
}

/// Patches in the order they take their ground: the land first, small plants last.
#[must_use]
pub fn order(plan: &Plan, shelf: &Shelf) -> Vec<PatchId> {
    let mut all: Vec<(i32, usize)> = plan
        .patches
        .iter()
        .enumerate()
        .filter(|(_, p)| !p.hidden)
        .map(|(i, p)| {
            let rank = |k: &Pick| {
                let kind = shelf.get(&k.kind)?;
                let family = match kind.card().family {
                    Family::Land => 1 << 24,
                    Family::Ways => 1 << 22,
                    Family::Buildings => 1 << 20,
                    _ => 0,
                };
                Some(family + kind.habits(&k.settings).rank)
            };
            (-p.mix.iter().filter_map(rank).max().unwrap_or(0), i)
        })
        .collect();
    all.sort_unstable();
    all.into_iter().map(|(_, i)| plan.patches[i].id).collect()
}

/// The ground that is taken already.
#[derive(Clone, Debug, Default)]
struct Clear {
    cells: HashMap<[i32; 2], Vec<u32>>,
    things: Vec<(Vec2, f32, f32, Option<Arc<Grown>>)>,
    bounds: Option<[Vec2; 2]>,
}

const CELL: f32 = 4.0;

impl Clear {
    fn add(&mut self, p: &Planted) {
        for s in &p.stands {
            let g = &p.models[s.model as usize].grown;
            let r = g.foot * s.place.size;
            if r <= 0.0 {
                continue;
            }
            let at = Vec2::new(s.place.at.x, s.place.at.z);
            let i = self.things.len() as u32;
            let f = s.place.turn * Vec3::Z;
            let grid = g.foot_grid.is_some().then(|| g.clone());
            self.things.push((at, s.place.size, f.x.atan2(f.z), grid));
            let [a, b] = self.bounds.unwrap_or([at; 2]);
            self.bounds = Some([a.min(at - r - CELL), b.max(at + r + CELL)]);
            let c = |v: Vec2| (v / CELL).floor().as_ivec2();
            let (lo, hi) = (c(at - r - 1.0), c(at + r + 1.0));
            for z in lo.y..=hi.y {
                for x in lo.x..=hi.x {
                    self.cells.entry([x, z]).or_default().push(i);
                }
            }
            // the radius, for those without an outline
            if self.things[i as usize].3.is_none() {
                self.things[i as usize].1 = r;
            }
        }
    }

    /// Metres to the nearest thing, negative inside it. Things further than a cell away count as
    /// far.
    fn at(&self, p: Vec2) -> f32 {
        if self.bounds.is_none_or(|[a, b]| p.cmplt(a).any() || p.cmpgt(b).any()) {
            return f32::INFINITY;
        }
        let c = (p / CELL).floor().as_ivec2();
        let mut d = f32::INFINITY;
        for i in self.cells.get(&[c.x, c.y]).into_iter().flatten() {
            let (at, size, yaw, grown) = &self.things[*i as usize];
            let away = p - *at;
            d = d.min(match grown.as_ref().and_then(|g| g.foot_grid.as_ref()) {
                None => away.length() - size,
                Some(g) => {
                    let (s, c) = yaw.sin_cos();
                    let own = Vec2::new(away.x * c - away.y * s, away.x * s + away.y * c) / *size;
                    let q = (own - Vec2::from(g.origin_xz)) / g.cell;
                    let top = Vec2::new(g.width as f32 - 1.0, g.depth as f32 - 1.0);
                    let on = q.clamp(Vec2::ZERO, top);
                    let v = g.v[on.y.round() as usize * g.width + on.x.round() as usize];
                    (v + (q - on).length() * g.cell) * size
                }
            });
        }
        d
    }
}

/// A level pad under a building, with a bank that runs out into the land.
fn pad(map: &Map, place: &Place, g: &Grown) -> LandChange {
    let r = g.foot * place.size;
    let bank = (r * 0.45).clamp(1.5, 9.0);
    let half = r + bank;
    let cell = map.cell.max(half / 200.0);
    let n = (2.0 * half / cell).ceil() as usize + 2;
    let mut one = Clear::default();
    one.add(&Planted {
        models: vec![Model { grown: Arc::new(g.clone()), dyes: Vec::new(), shape: 0 }],
        stands: vec![Stand { place: *place, model: 0 }],
        ..Planted::default()
    });
    let at = Vec2::new(place.at.x, place.at.z);
    let from = at - half;
    let height = (0..n * n)
        .map(|i| {
            let p = from + Vec2::new((i % n) as f32, (i / n) as f32) * cell;
            let d = if g.foot_grid.is_some() { one.at(p) } else { p.distance(at) - r };
            // a little uneven, as ground is
            let own = 0.02 * crate::map::wave(p.x * 0.9, p.y * 0.9);
            let t = (1.0 - (d - 0.4) / (bank - 0.6)).clamp(0.0, 1.0);
            [place.at.y + own, t * t * (3.0 - 2.0 * t)]
        })
        .collect();
    LandChange { width: n, depth: n, origin_xz: from.into(), cell, height, matter: Vec::new(), colour: None }
}

struct Wanted {
    key: u64,
    kind: Arc<dyn Kind>,
    pick: Pick,
    seed: u64,
    draft: bool,
    water: Option<f32>,
    role: (PatchId, u64),
}

impl Grower {
    #[must_use]
    pub fn new(shelf: Shelf) -> Self {
        Self {
            shelf,
            grown: HashMap::new(),
            filled: HashMap::new(),
            last: HashMap::new(),
            lands: HashMap::new(),
            stood: HashMap::new(),
            round: 0,
        }
    }

    /// Everything at once, for games and tests.
    #[must_use]
    pub fn grow(&mut self, job: &Job) -> World {
        let mut done = None;
        self.run(job, &|| false, &mut |w| done = Some(w));
        done.unwrap_or_else(|| World::bare(job.map.clone()))
    }

    /// Works a plan out and hands over the world, first with what is there already and again when
    /// everything is grown. `stop` ends it early, when there is a newer plan.
    pub fn run(&mut self, job: &Job, stop: &(dyn Fn() -> bool + Sync), emit: &mut dyn FnMut(World)) {
        self.round += 1;
        // a new thing may take other ground, and then other things are needed
        for _ in 0..5 {
            let (world, missing) = self.build(job);
            let busy = !missing.is_empty();
            emit(world);
            if !busy || stop() {
                break;
            }
            if self.raise(missing, stop, &mut |me| emit(me.build(job).0)) {
                return;
            }
        }
        let round = self.round;
        self.grown.retain(|_, g| round - g.1 < 24);
        self.lands.retain(|_, l| round - l.1 < 6);
        self.filled.retain(|id, _| job.plan.get(*id).is_some());
        self.last.retain(|k, _| job.plan.get(k.0).is_some());
        self.stood.retain(|id, _| job.plan.get(*id).is_some());
    }

    /// Grows what is missing on all cores. True when it was stopped.
    fn raise(&mut self, wanted: Vec<Wanted>, stop: &(dyn Fn() -> bool + Sync), look: &mut dyn FnMut(&mut Self)) -> bool {
        let next = AtomicUsize::new(0);
        let done = Mutex::new(Vec::new());
        let hands = std::thread::available_parallelism().map_or(2, usize::from).min(wanted.len());
        let round = self.round;
        std::thread::scope(|s| {
            let all: Vec<_> = (0..hands)
                .map(|_| {
                    s.spawn(|| {
                        while !stop() {
                            let Some(w) = wanted.get(next.fetch_add(1, Ordering::Relaxed)) else { break };
                            let ask = Ask { draft: w.draft, water_m: w.water, ..Ask::new(&w.pick.settings, w.seed) };
                            let grown = grow(&*w.kind, &ask);
                            if let Ok(mut d) = done.lock() {
                                d.push((w.key, w.role, grown));
                            }
                        }
                    })
                })
                .collect();
            // show what is there every now and then
            let mut shown = Instant::now();
            while all.iter().any(|h| !h.is_finished()) {
                std::thread::sleep(Duration::from_millis(4));
                if shown.elapsed() > Duration::from_millis(700) && !stop() {
                    let fresh = done.lock().map(|mut d| std::mem::take(&mut *d)).unwrap_or_default();
                    if !fresh.is_empty() {
                        self.keep(fresh, round);
                        look(self);
                    }
                    shown = Instant::now();
                }
            }
        });
        self.keep(done.into_inner().unwrap_or_default(), round);
        stop()
    }

    fn keep(&mut self, fresh: Vec<(u64, (PatchId, u64), Outcome)>, round: u32) {
        for (key, role, g) in fresh {
            self.last.insert(role, g.clone());
            self.grown.insert(key, (g, round));
        }
    }

    /// The world from what is grown, and what is missing in it.
    fn build(&mut self, job: &Job) -> (World, Vec<Wanted>) {
        let shelf = self.shelf.clone();
        let mut map = job.map.clone();
        // the land as it is, and as it was asked for: the first follows the viewer
        let mut land = Arc::as_ptr(&job.map) as u64;
        let mut asked_land = land;
        let areas = Arc::new(Areas::of(&job.plan, &shelf));
        let keep: Vec<&Area> = areas.free().collect();
        let mut taken = hash(&keep.iter().map(|a| (a.patch, a.bounds, job.plan.get(a.patch).map(|p| &p.shape), a.edge(Vec2::ZERO))).collect::<Vec<_>>());
        let mut missing: Vec<Wanted> = Vec::new();
        let mut asked: HashSet<u64> = HashSet::new();
        let mut done: HashMap<PatchId, Arc<Planted>> = HashMap::new();
        let mut before: Vec<Arc<Planted>> = Vec::new();
        let order = order(&job.plan, &shelf);
        // small things may have the right of way and are still grown only near by; further out what
        // stands is not certain yet, and is looked at again when one gets there
        let mut known = Window::EVERYWHERE;
        for id in order {
            let Some(patch) = job.plan.get(id) else { continue };
            let mut out = Planted { id, ..Planted::default() };
            let mut mix = patch.clone();
            mix.mix.retain(|p| {
                let known = shelf.get(&p.kind).is_some();
                if !known {
                    out.trouble.push(format!("This program does not know \"{}\"", p.kind));
                }
                known
            });
            // an area takes no part in what grows
            let area = |p: &Pick| shelf.get(&p.kind).is_some_and(|k| k.card().family == Family::Areas);
            mix.mix.iter_mut().filter(|p| area(p)).for_each(|p| p.share = 0.0);
            let Some(habits) = habits(&mix, &shelf) else { continue };
            // those that are one with the drawing
            for (pick, h) in mix.mix.iter().zip(&habits) {
                let Some(kind) = shelf.get(&pick.kind) else { continue };
                if !whole(&**kind, h, &mix.shape) || area(pick) {
                    continue;
                }
                let key = join(join(land, self.key(&**kind, pick, mix.seed, false, None)), hash(&(&mix.shape, mix.rules.wider)));
                let found = self.grown.get_mut(&key).map(|g| {
                    g.1 = self.round;
                    g.0.clone()
                });
                let grown = found.unwrap_or_else(|| {
                    let g = along(&**kind, &mix, pick, &*map);
                    self.grown.insert(key, (g.clone(), self.round));
                    g
                });
                match &*grown {
                    Ok(g) => {
                        if let Some(c) = &g.land {
                            land = key;
                            asked_land = key;
                            map = self.lay(land, &map, std::slice::from_ref(&**c));
                        }
                        let place = Place {
                            key: u64::MAX,
                            pick: 0,
                            variant: 0,
                            at: Vec3::ZERO,
                            turn: Quat::IDENTITY,
                            size: if g.land.is_some() && g.parts.is_empty() { 0.0 } else { 1.0 },
                            late: 0.0,
                            depth: 0.0,
                        };
                        out.stands.push(Stand { place, model: out.models.len() as u32 });
                        out.models.push(model(&**kind, pick, g, key));
                    }
                    Err(e) => trouble(&mut out, e),
                }
            }
            // those that stand here and there on it
            let mut recipe = 0;
            let any = mix.mix.iter().zip(&habits).any(|(p, h)| p.share > 0.0 && shelf.get(&p.kind).is_some_and(|k| !whole(&**k, h, &mix.shape)));
            if any {
                let keep: Vec<&Area> = keep.iter().copied().filter(|a| a.patch != id).collect();
                let clear = |p: Vec2| free(&keep, before.iter().map(|b| &b.taken), p);
                let around = Around { ground: &*map, clear: &clear, others: &job.plan.patches };
                let windows = windows(job, &mix, &habits);
                let (places, name) = self.places(&mix, &habits, around, join(asked_land, taken), &windows, known);
                recipe = name;
                out.partly = windows.iter().any(|w| *w != Window::EVERYWHERE);
                let nowhere = Window { min: Vec2::ZERO, max: Vec2::ZERO };
                known = windows.iter().fold(known, |k, w| common(&k, &inner(w)).unwrap_or(nowhere));
                self.stand(job, &shelf, &mix, &habits, &places, &mut out, &mut missing, &mut asked);
            }
            // build on it: the ground follows, and those who stand on a slope come level
            let pads: Vec<LandChange> = out
                .stands
                .iter()
                .filter(|s| habits.get(s.place.pick).is_some_and(|h| h.levels) && s.place.size > 0.0)
                .map(|s| pad(&map, &s.place, &out.models[s.model as usize].grown))
                .collect();
            // the shapes say how much ground each takes
            let mut shapes: Vec<u64> = out.models.iter().map(|m| m.shape).collect();
            shapes.sort_unstable();
            shapes.dedup();
            let name = hash(&(id, recipe, &mix.edits, shapes, out.waiting > 0));
            if !pads.is_empty() {
                let what: Vec<_> = out.stands.iter().map(|s| (s.place, out.models[s.model as usize].grown.foot)).collect();
                land = join(land, hash(&what));
                asked_land = join(asked_land, name);
                map = self.lay(land, &map, &pads);
            }
            taken = join(taken, name);
            // what is as it was stays the same one, and whoever draws it has nothing to do
            let out = match self.stood.get(&id).filter(|o| o.same(&out)) {
                Some(old) => old.clone(),
                None => {
                    let mut c = Clear::default();
                    c.add(&out);
                    out.taken = c;
                    Arc::new(out)
                }
            };
            self.stood.insert(id, out.clone());
            if out.taken.bounds.is_some() {
                before.push(out.clone());
            }
            done.insert(id, out);
        }
        drop(keep);
        let planted = job.plan.patches.iter().filter_map(|p| done.remove(&p.id)).collect();
        (World { map, planted, areas }, missing)
    }

    fn lay(&mut self, key: u64, map: &Arc<Map>, changes: &[LandChange]) -> Arc<Map> {
        let round = self.round;
        let l = self.lands.entry(key).or_insert_with(|| {
            let mut m = (**map).clone();
            changes.iter().for_each(|c| m.change(c));
            (Arc::new(m), round)
        });
        l.1 = round;
        l.0.clone()
    }

    fn key(&self, kind: &dyn Kind, pick: &Pick, seed: u64, draft: bool, water: Option<i32>) -> u64 {
        let set = pick.settings.shape_only(kind.settings());
        hash(&(&pick.kind, &set, seed, draft, water))
    }

    /// The places of a patch, and a name for how they were found. A longer stroke only looks at
    /// the ground it added, and a viewer who moves on only at the ground that comes into sight.
    fn places(&mut self, patch: &Patch, habits: &[Habits], around: Around<'_>, before: u64, windows: &[Window], known: Window) -> (Vec<Place>, u64) {
        let picks: Vec<_> = patch.mix.iter().map(|p| (p.places_name(), p.share, p.cell)).collect();
        let own = patch.rules.own.patches();
        let asks: Vec<_> = around.others.iter().filter(|o| own.iter().any(|n| n.eq_ignore_ascii_case(&o.name))).map(|o| (&o.name, &o.shape, o.rules.wider)).collect();
        let rest = join(before, hash(&(picks, habits, &patch.rules, patch.seed, asks)));
        let name = join(rest, hash(&patch.shape));
        let old = self.filled.remove(&patch.id).filter(|f| f.rest == rest);
        let fresh = |w: &[Window]| Arc::new(fill_all(patch, habits, around, &w.iter().map(|w| vec![*w]).collect::<Vec<_>>()));
        let places = match old {
            Some(f) if f.shape == patch.shape && f.windows == windows && f.known == known => f.places,
            Some(f) => {
                let new = if f.shape == patch.shape { Some(None) } else { changed(&f.shape, &patch.shape, patch, habits).map(Some) };
                match new {
                    Some(stroke) => {
                        // what is known and still wanted, for each pick
                        let kept: Vec<Option<Window>> = f.windows.iter().zip(windows).map(|(o, n)| common(&inner(o), n)).collect();
                        // where the drawing changed, and where what comes first is only known now
                        let mut again = Vec::new();
                        minus(&known, common(&f.known, &known)).into_iter().chain(stroke).for_each(|w| add(&mut again, w));
                        let need = |i: usize| {
                            let mut all = minus(&windows[i], kept[i]);
                            all.extend(kept[i].iter().flat_map(|k| again.iter().filter_map(|a| common(k, a))));
                            all
                        };
                        let keeps = |p: &&Place| {
                            let at = Vec2::new(p.at.x, p.at.z);
                            kept[p.pick].is_some_and(|k| k.holds(at)) && !again.iter().any(|a| a.holds(at))
                        };
                        let mut all: Vec<Place> = f.places.iter().filter(keeps).copied().collect();
                        all.extend(fill_all(patch, habits, around, &(0..windows.len()).map(need).collect::<Vec<_>>()));
                        Arc::new(all)
                    }
                    None => fresh(windows),
                }
            }
            None => fresh(windows),
        };
        self.filled.insert(patch.id, Filled { rest, shape: patch.shape.clone(), windows: windows.to_vec(), known, places: places.clone() });
        let mut places = (*places).clone();
        let all = windows.iter().fold(Window { min: Vec2::INFINITY, max: Vec2::NEG_INFINITY }, |a, b| Window { min: a.min.min(b.min), max: a.max.max(b.max) });
        apply_edits(patch, habits, around.ground, Some(all), &mut places);
        (places, name)
    }

    #[allow(clippy::too_many_arguments)]
    fn stand(
        &mut self,
        job: &Job,
        shelf: &Shelf,
        patch: &Patch,
        habits: &[Habits],
        places: &[Place],
        out: &mut Planted,
        missing: &mut Vec<Wanted>,
        asked: &mut HashSet<u64>,
    ) {
        let held = job.held == Some(patch.id);
        // what a place wants, to its model
        let mut known: HashMap<(usize, u32, i32), Option<u32>> = HashMap::new();
        for place in places {
            let Some(h) = habits.get(place.pick) else { continue };
            let step = h.fits_water.filter(|s| *s > 0.0);
            let water = step.map(|s| (place.depth / s).floor().max(0.0) as i32);
            let edit = patch.edits.get(&place.key).filter(|e| e.seed.is_some() || e.pick.is_some());
            let id = (place.pick, place.variant, water.unwrap_or(-1));
            let found = match (edit, known.get(&id)) {
                (None, Some(m)) => *m,
                _ => {
                    let pick = edit.and_then(|e| e.pick.as_ref()).unwrap_or(&patch.mix[place.pick]);
                    let Some(kind) = shelf.get(&pick.kind) else { continue };
                    let own = patch.seed ^ hash(&pick.kind) ^ u64::from(place.variant).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                    let seed = edit.and_then(|e| e.seed).unwrap_or(own);
                    let key = self.key(&**kind, pick, seed, held, water);
                    let role = (patch.id, hash(&(&pick.kind, seed, water)));
                    let grown = match self.grown.get_mut(&key) {
                        Some(g) => {
                            g.1 = self.round;
                            self.last.insert(role, g.0.clone());
                            Some(g.0.clone())
                        }
                        None => {
                            if asked.insert(key) {
                                missing.push(Wanted {
                                    key,
                                    kind: kind.clone(),
                                    pick: pick.clone(),
                                    seed,
                                    draft: held,
                                    water: step.zip(water).map(|(s, k)| s * (k as f32).max(0.5)),
                                    role,
                                });
                            }
                            self.last.get(&role).cloned()
                        }
                    };
                    let m = grown.and_then(|g| match &*g {
                        Ok(g) => {
                            out.models.push(model(&**kind, pick, g, Arc::as_ptr(g) as u64));
                            Some(out.models.len() as u32 - 1)
                        }
                        Err(e) => {
                            trouble(out, e);
                            None
                        }
                    });
                    if edit.is_none() {
                        known.insert(id, m);
                    }
                    m
                }
            };
            match found {
                Some(model) => out.stands.push(Stand { place: *place, model }),
                None => out.waiting += 1,
            }
        }
    }
}

fn trouble(out: &mut Planted, e: &str) {
    if !out.trouble.iter().any(|t| t == e) {
        out.trouble.push(e.into());
    }
}

/// A mistake in one builder must not take the tool with it.
fn grow(kind: &dyn Kind, ask: &Ask<'_>) -> Outcome {
    let name = &kind.card().name;
    let grown = catch_unwind(AssertUnwindSafe(|| kind.grow(ask)));
    Arc::new(match grown {
        Ok(Ok(g)) => Ok(Arc::new(g)),
        Ok(Err(e)) => Err(format!("{name}: {e}")),
        Err(_) => Err(format!("{name} cannot be grown with these settings")),
    })
}

fn along(kind: &dyn Kind, patch: &Patch, pick: &Pick, map: &Map) -> Outcome {
    let up = |p: &Vec2| Vec3::new(p.x, map.height(p.x, p.y), p.y);
    let (line, width) = match &patch.shape {
        Shape::Line { width, .. } => (patch.shape.curve(0.5).iter().map(up).collect(), *width),
        Shape::Spots(s) => (s.iter().map(|s| up(&s.at)).collect::<Vec<_>>(), 0.0),
        _ => (Vec::new(), 0.0),
    };
    grow(
        kind,
        &Ask {
            line: &line,
            width: (width + 2.0 * patch.rules.wider).max(0.0),
            shape: Some(&patch.shape),
            ground: Some(map),
            ..Ask::new(&pick.settings, patch.seed)
        },
    )
}

fn model(kind: &dyn Kind, pick: &Pick, g: &Arc<Grown>, shape: u64) -> Model {
    let all = kind.settings();
    let dye = |key: &str| {
        let s = all.iter().find(|s| s.key == key && s.changes == Changes::Look)?;
        match pick.settings.get(s) {
            Value::Colour(c) => c,
            _ => None,
        }
    };
    let dyes = g.parts.iter().map(|p| dye(p.skin.dye).or(p.skin.colour)).collect();
    Model { grown: g.clone(), dyes, shape }
}

/// The ground on which each pick of a patch is grown around the viewer.
fn windows(job: &Job, patch: &Patch, habits: &[Habits]) -> Vec<Window> {
    let [lo, hi] = job.map.bounds().map(Vec2::from);
    let more = Vec2::splat(patch.rules.wider + patch.rules.soft_edge.max(0.0) + RIM);
    let [a, b] = patch.shape.bounds().unwrap_or_default();
    let (lo, hi) = (lo.max(a - more), hi.min(b + more));
    let one = |h: &Habits| {
        let w = job.near.map(|n| n.window(sight(h, &patch.rules) * n.far));
        // when all of it is in sight it is all the same where one stands
        w.filter(|w| !(w.min.cmplt(lo).all() && w.max.cmpgt(hi).all())).unwrap_or(Window::EVERYWHERE)
    };
    habits.iter().map(one).collect()
}

/// At the rim of a window one cannot know yet what will come into the way from outside, so what
/// stands so close to it is worked out again when the window moves on.
const RIM: f32 = 30.0;

fn inner(w: &Window) -> Window {
    if *w == Window::EVERYWHERE { *w } else { Window { min: w.min + RIM, max: w.max - RIM } }
}

fn common(a: &Window, b: &Window) -> Option<Window> {
    let w = Window { min: a.min.max(b.min), max: a.max.min(b.max) };
    w.min.cmplt(w.max).all().then_some(w)
}

/// What is left of a box when another one, that lies in it, is cut out.
fn minus(all: &Window, cut: Option<Window>) -> Vec<Window> {
    let Some(c) = cut else { return vec![*all] };
    let of = |a: [f32; 2], b: [f32; 2]| Window { min: a.into(), max: b.into() };
    let (lo, hi) = (all.min, all.max);
    let four = [
        of([lo.x, lo.y], [hi.x, c.min.y]),
        of([lo.x, c.max.y], [hi.x, hi.y]),
        of([lo.x, c.min.y], [c.min.x, c.max.y]),
        of([c.max.x, c.min.y], [hi.x, c.max.y]),
    ];
    four.into_iter().filter(|w| w.min.cmplt(w.max).all()).collect()
}

/// Adds a box to others, without the ground they have already.
fn add(all: &mut Vec<Window>, w: Window) {
    let mut left = vec![w];
    for o in all.iter() {
        left = left.iter().flat_map(|l| minus(l, common(l, o))).collect();
    }
    all.extend(left);
}

/// [`fill_in`] on all cores when there is much to do.
fn fill_all(patch: &Patch, habits: &[Habits], around: Around<'_>, windows: &[Vec<Window>]) -> Vec<Place> {
    let hands = std::thread::available_parallelism().map_or(1, usize::from);
    let more = patch.rules.wider + patch.rules.soft_edge.max(0.0);
    let bounds = patch.shape.bounds().filter(|_| matches!(patch.shape, Shape::Painted(_) | Shape::Outline { .. }));
    let Some(all) = bounds.map(|[a, b]| Window { min: a - more, max: b + more + 1.0e-3 }) else {
        return fill_in(patch, habits, around, windows);
    };
    // strips of about as many things each
    let mut work: Vec<(usize, Window)> = Vec::new();
    for (i, (h, ws)) in habits.iter().zip(windows).enumerate().filter(|(i, _)| patch.mix[*i].share > 0.0) {
        for w in ws.iter().filter_map(|w| common(w, &all)) {
            let wide = w.max - w.min;
            let count = wide.x * wide.y / (h.spacing * h.size[1]).max(0.05).powi(2) * patch.rules.thick.max(0.2);
            let long = if wide.x > wide.y { Vec2::X } else { Vec2::Y };
            let parts = ((count / 1500.0) as usize).clamp(1, hands * 6).min((wide.max_element() / (8.0 * h.spacing)) as usize + 1);
            let cut = |k: usize| w.min + wide * long * (k as f32 / parts as f32);
            for k in 0..parts {
                let max = if k + 1 == parts { w.max } else { cut(k + 1) + wide * (Vec2::ONE - long) };
                work.push((i, Window { min: cut(k), max }));
            }
        }
    }
    let one = |(i, w): &(usize, Window)| {
        let mut ws = vec![Vec::new(); habits.len()];
        ws[*i].push(*w);
        fill_in(patch, habits, around, &ws)
    };
    if work.len() < 3 {
        return work.iter().flat_map(one).collect();
    }
    let next = AtomicUsize::new(0);
    let mut out: Vec<(usize, Vec<Place>)> = std::thread::scope(|s| {
        let all: Vec<_> = (0..hands.min(work.len()))
            .map(|_| {
                s.spawn(|| {
                    let mut mine = Vec::new();
                    while let Some((k, w)) = { let k = next.fetch_add(1, Ordering::Relaxed); work.get(k).map(|w| (k, w)) } {
                        mine.push((k, one(w)));
                    }
                    mine
                })
            })
            .collect();
        all.into_iter().flat_map(|h| h.join().unwrap_or_else(|e| std::panic::resume_unwind(e))).collect()
    });
    out.sort_unstable_by_key(|o| o.0);
    out.into_iter().flat_map(|o| o.1).collect()
}

/// The box in which two drawings can differ, when only strokes were added or taken away.
fn changed(old: &Shape, new: &Shape, patch: &Patch, habits: &[Habits]) -> Option<Window> {
    let (Shape::Painted(a), Shape::Painted(b)) = (old, new) else { return None };
    let same = a.iter().zip(b).take_while(|(a, b)| a == b).count();
    let mut w = Window { min: Vec2::INFINITY, max: Vec2::NEG_INFINITY };
    for s in a[same..].iter().chain(&b[same..]) {
        // of a stroke that goes on, only the new end counts
        let skip = match (a.get(same), b.get(same)) {
            (Some(a), Some(b)) if a.radius == b.radius && a.amount == b.amount && a.erase == b.erase && a.points.len().min(b.points.len()) > 1 => {
                a.points.iter().zip(&b.points).take_while(|(a, b)| a == b).count().saturating_sub(1)
            }
            _ => 0,
        };
        for p in s.points.iter().skip(skip) {
            w.min = w.min.min(*p - s.radius);
            w.max = w.max.max(*p + s.radius);
        }
    }
    let largest = habits.iter().map(|h| h.spacing * h.size[1]).fold(0.0, f32::max) * patch.rules.size.max(1.0);
    let edge = patch.rules.wider.abs() + patch.rules.soft_edge + largest * 3.0;
    // a formula may look at the edge from anywhere
    let own = &patch.rules.own;
    let follows = patch.rules.thick_follows.iter().chain(&patch.rules.size_follows).any(|f| f.what == foreplay_bouquet::FollowWhat::Edge);
    if follows || [&own.thick, &own.size, &own.facing].iter().any(|t| t.to_lowercase().contains("edge")) {
        return None;
    }
    w.min -= edge;
    w.max += edge;
    Some(w)
}

/// From the thing's own space to the map.
#[must_use]
pub fn matrix(p: &Place) -> Mat4 {
    Mat4::from_scale_rotation_translation(Vec3::splat(p.size), p.turn, p.at)
}
