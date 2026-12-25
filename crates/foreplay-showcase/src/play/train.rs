//! The steam train on Trail Island (`foreplay-rail`): it runs from station to station, one walks
//! about in it, and it can be driven by hand.
//!
//! Making the carriages light enough for a game takes a while, so that is done beside the game and
//! kept in files; the train appears when everything is ready.

use super::{Texture, TexturedDraw};
use crate::cave::file;
use crate::mesh::{Mesh, Vertex, mat};
use crate::railway::{self, Railway};
use bevy_math::{Affine3A, Mat4, Vec2, Vec3};
use foreplay_rail::bench::{Bench, Shop, bench_id, poses};
use foreplay_rail::lite::{Lite, Piece, STEPS, Step, cook_id};
use foreplay_rail::ride::{Cars, Driver, Pace, Plan, Running};
use foreplay_rail::model::{Door, Way};
use foreplay_rail::track::bays;
use foreplay_rail::train::{Stock, Working, puffs};
use foreplay_rail::{cab, engine};
use std::collections::HashMap;
use std::sync::mpsc::{Receiver, TryRecvError};
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock, Mutex};

/// Bones, pages and corners of one piece, ready to draw.
#[derive(Clone, Debug)]
struct Part {
    bone: u16,
    page: u16,
    clear: bool,
    mesh: Arc<Mesh>,
}

/// A vehicle at every step of detail.
#[derive(Debug)]
struct Look {
    pages: Vec<[Texture; 3]>,
    steps: Vec<Vec<Part>>,
    /// Half its length and its middle, along its own axis.
    half: f32,
    mid: f32,
    doors: Vec<Door>,
    /// The finest step weighs more than all the others: it stays in its file until someone comes
    /// close. Without a file it is `steps[0]`.
    fine: Option<PathBuf>,
    close: Mutex<Close>,
}

/// The finest step of a vehicle.
#[derive(Debug, Default)]
enum Close {
    #[default]
    Away,
    Coming(Receiver<Vec<Part>>),
    Here(Arc<Vec<Part>>),
}

/// It is fetched this near and let go this far off, metres.
const FETCH: f32 = 14.0;
const LEAVE: f32 = 45.0;

impl Look {
    /// The finest step for somebody `far` away; `None` while it is on its way.
    fn close(&self, far: f32, wait: bool) -> Option<Arc<Vec<Part>>> {
        let path = self.fine.as_ref()?;
        let mut c = self.close.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if far > LEAVE {
            *c = Close::Away;
        } else if far < FETCH && matches!(*c, Close::Away) {
            let (tell, from) = std::sync::mpsc::channel();
            let path = path.clone();
            let spawned = std::thread::Builder::new().name("train near".into()).spawn(move || {
                let step = file::read(&path).and_then(|b| Lite::from_bytes(&b)).and_then(|l| l.steps.into_iter().next());
                // nobody listens any more: they have walked away
                let _ = tell.send(step.unwrap_or_default().into_iter().map(part).collect());
            });
            if spawned.is_ok() {
                *c = Close::Coming(from);
            }
        }
        if let Close::Coming(from) = &*c {
            let got = if wait { from.recv().ok() } else { from.try_recv().ok() };
            if let Some(g) = got {
                *c = Close::Here(Arc::new(g));
            }
        }
        // an empty step is a file that went away: the next step does
        if let Close::Here(p) = &*c { (!p.is_empty()).then(|| p.clone()) } else { None }
    }
}

fn part(p: Piece) -> Part {
    Part { bone: p.bone, page: p.page, clear: p.clear, mesh: Arc::new(Mesh { vertices: p.dots.iter().map(|d| vertex(d, p.clear)).collect(), indices: p.tris }) }
}

enum News {
    Car(usize, Option<Arc<Plan>>, Arc<Look>),
    Bays(Vec<Look>),
}

fn vertex(d: &foreplay_rail::lite::Dot, clear: bool) -> Vertex {
    let glossy = d.coat > 0.4;
    Vertex {
        pos: d.pos,
        normal: d.normal,
        uv: d.uv,
        color: [d.color[0], d.color[1], d.color[2], if clear { d.color[3] } else { d.lamp }],
        mat: if clear { mat::ROOM_GLASS } else if glossy { mat::ROOM_GLOSS } else { mat::ROOM },
        aux: if clear { d.lamp } else { d.metal },
        wind: d.rough,
        ao: d.sky,
    }
}

fn look(l: Lite, doors: Vec<Door>, fine: Option<PathBuf>) -> Look {
    let image = |w: u32, h: u32, b: Vec<u8>| -> Texture { Arc::new(image::RgbaImage::from_raw(w, h, b).expect("a whole page")) };
    let (mut lo, mut hi) = (f32::MAX, f32::MIN);
    for d in l.steps.iter().flatten().flat_map(|p| &p.dots) {
        (lo, hi) = (lo.min(d.pos[2]), hi.max(d.pos[2]));
    }
    Look {
        pages: l.pages.into_iter().map(|p| [image(p.wide, p.high, p.color), image(p.wide, p.high, p.bend), image(p.wide, p.high, p.shine)]).collect(),
        steps: l.steps.into_iter().map(|s| s.into_iter().map(part).collect()).collect(),
        half: (hi - lo) * 0.5,
        mid: (hi + lo) * 0.5,
        doors,
        fine,
        close: Mutex::default(),
    }
}

const NAME: &str = "train-";

/// Reads a light model from its files, or works it out and writes them. The finest step has a file
/// of its own, named in the answer, when there is a coarser one; `steps[0]` is empty then.
fn fetch(name: &str, id: u64, make: impl FnOnce() -> Lite) -> (Lite, Option<PathBuf>) {
    let folder = if cfg!(test) { None } else { file::folder() };
    let path = |part: &str| folder.as_ref().map(|d| d.join(format!("{NAME}{name}{part}-{id:016x}.bin")));
    let (all, fine) = (path("_far"), path("_near"));
    if let Some(l) = all.as_deref().and_then(file::read).and_then(|b| Lite::from_bytes(&b)) {
        let split = l.steps.first().is_some_and(Vec::is_empty);
        if !split || fine.as_ref().is_some_and(|f| f.exists()) {
            return (l, fine.filter(|_| split));
        }
    }
    let mut l = make();
    let keep = |p: &Path, part: &str, l: &Lite| file::write(p, &format!("{NAME}{name}{part}-"), &l.to_bytes()).map_err(|e| crate::load_log::note(&format!("[train] {name} not kept: {e}"))).is_ok();
    let mut apart = None;
    if l.steps.len() > 1 && let Some(p) = fine {
        let near = Lite { pages: vec![], steps: vec![std::mem::take(&mut l.steps[0])] };
        if keep(&p, "_near", &near) { apart = Some(p) } else { l.steps[0] = near.steps.into_iter().next().unwrap_or_default() }
    }
    if let Some(p) = all {
        keep(&p, "_far", &l);
    }
    (l, apart)
}

/// Vehicles that differ only in their number share a model.
fn kind(s: Stock) -> &'static str {
    match s {
        Stock::Engine => "engine",
        Stock::Tender => "tender",
        Stock::Van(_) => "van",
        Stock::Sleeping(_) => "sleeping",
        Stock::Dining => "dining",
        Stock::Saloon => "saloon",
    }
}

fn title(s: Stock) -> &'static str {
    match s {
        Stock::Engine => "engine",
        Stock::Tender => "tender",
        Stock::Van(_) => "luggage van",
        Stock::Sleeping(_) => "sleeping car",
        Stock::Dining => "dining car",
        Stock::Saloon => "saloon",
    }
}

const VARIANTS: u32 = 6;

fn work(rail: &Railway, tell: &std::sync::mpsc::Sender<News>) {
    let t = std::time::Instant::now();
    let id = cook_id();
    let near = [Step { fine: 0.0025, long: 9.0, least: 0.0, painted: true }];
    let looks = (0..VARIANTS).map(|v| look(fetch(&format!("bay{v}"), id, || Lite::new(&railway::near_bay(&rail.track, v), &[], &near)).0, vec![], None)).collect();
    if tell.send(News::Bays(looks)).is_err() {
        return;
    }
    let straight = foreplay_rail::alignment::Alignment::straight(400.0, 50.0);
    let rest = rail.train.at(&straight, 0.0);
    let mut known: HashMap<&str, (Option<Arc<Plan>>, Arc<Look>)> = HashMap::new();
    for (i, s) in rail.train.stock.iter().enumerate() {
        let (plan, look) = known.entry(kind(*s)).or_insert_with(|| {
            let model = s.build();
            // pipes and rods want a finer hand than rooms
            let mut steps = STEPS;
            if matches!(s, Stock::Engine | Stock::Tender) {
                (steps[0].fine, steps[1].fine) = (0.0005, 0.002);
            }
            let (l, fine) = fetch(kind(*s), id, || Lite::new(&model, &rest[i].pose, &steps));
            (s.plan(&model).map(Arc::new), Arc::new(look(l, model.doors, fine)))
        });
        if tell.send(News::Car(i, plan.clone(), look.clone())).is_err() {
            return;
        }
    }
    crate::load_log::note(&format!("[train] ready in {:?}", t.elapsed()));
}

/// A vehicle that can be opened: its pieces, each on a bone of its own.
struct Opened {
    bench: Bench,
    /// Where the pieces lie when all are out, as the model was made.
    laid: Vec<Vec3>,
    look: Look,
}

/// Works out how a vehicle opens, or reads it from its files.
fn opened(s: Stock) -> Opened {
    let id = bench_id();
    let folder = if cfg!(test) { None } else { file::folder() };
    let path = |part: &str| folder.as_ref().map(|d| d.join(format!("{NAME}open_{}_{part}-{id:016x}.bin", kind(s))));
    let (parts, looks) = (path("parts"), path("look"));
    let read = |p: &Option<PathBuf>| p.as_deref().and_then(file::read);
    let kept = read(&parts).and_then(|b| Bench::from_bytes(&b)).zip(read(&looks).and_then(|b| Lite::from_bytes(&b)));
    let (bench, lite) = kept.unwrap_or_else(|| {
        let (bench, laid) = Bench::new(s);
        let mut steps = [STEPS[1], STEPS[2], STEPS[3]];
        if matches!(s, Stock::Engine | Stock::Tender) {
            steps[0].fine = 0.002;
        }
        let lite = Lite::new(&laid, &[], &steps);
        for (p, part, b) in [(&parts, "parts", bench.to_bytes()), (&looks, "look", lite.to_bytes())] {
            if let Some(p) = p && let Err(e) = file::write(p, &format!("{NAME}open_{}_{part}-", kind(s)), &b) {
                crate::load_log::note(&format!("[train] {} not kept: {e}", kind(s)));
            }
        }
        (bench, lite)
    });
    Opened { laid: bench.places(|_| 1.0), look: look(lite, vec![], None), bench }
}

/// The vehicle somebody is working on.
struct Work {
    car: usize,
    it: Arc<Opened>,
    shop: Shop,
    /// The piece looked at.
    aim: Option<u32>,
    /// Pieces that have to come off before it.
    before: usize,
    /// The piece E was pressed on, whether it is to be off, and for how long E has been held.
    goal: Option<(u32, bool, f32)>,
    /// Seconds since it came into view.
    held: f32,
    /// Ticks: one does not have to look again at every one of them.
    ticks: u32,
}

impl Work {
    /// Turns the next piece on the way to `aim`.
    fn turn(&mut self, aim: u32) -> Option<String> {
        let b = &self.it.bench;
        let k = self.shop.towards(b, aim);
        let first = if k == aim { "" } else { "In the way. " };
        let p = &b.parts[k as usize];
        Some(match self.shop.turn(b, k) {
            Ok(true) if p.tool.is_empty() => format!("{first}Off: {}, {:.0} kg", self::say(&p.name), p.kg.max(1.0)),
            Ok(true) => format!("{first}Off: {}, {:.0} kg ({})", self::say(&p.name), p.kg.max(1.0), p.tool),
            Ok(false) => format!("{first}Back on: {}", self::say(&p.name)),
            Err(j) => format!("The {} is in the way", self::say(&b.parts[j as usize].name)),
        })
    }
}

/// From this near one can begin, and beyond this one has given up, metres.
const BESIDE: f32 = 8.0;
const GONE: f32 = 120.0;
/// How far one can point at a piece.
const REACH: f32 = 16.0;
/// The train waits this long for its doors to shut.
const HOLD: f32 = 2.9;

/// "bogie axle wheel 2 left" as one would say it.
fn say(name: &str) -> String {
    let side = name.split(' ').find(|w| matches!(*w, "left" | "right"));
    let mut words: Vec<&str> = vec![];
    for w in name.split(' ').filter(|w| !matches!(*w, "left" | "right") && w.parse::<u32>().is_err()) {
        if !words.contains(&w) {
            words.push(w);
        }
    }
    side.into_iter().chain(words).collect::<Vec<_>>().join(" ")
}

/// Where a ray first meets a triangle.
fn meets(o: Vec3, d: Vec3, t: [Vec3; 3]) -> Option<f32> {
    let (a, b) = (t[1] - t[0], t[2] - t[0]);
    let p = d.cross(b);
    let det = a.dot(p);
    if det.abs() < 1e-9 {
        return None;
    }
    let s = o - t[0];
    let u = s.dot(p) / det;
    let q = s.cross(a);
    let v = d.dot(q) / det;
    let far = b.dot(q) / det;
    (u >= 0.0 && v >= 0.0 && u + v <= 1.0 && far > 0.0).then_some(far)
}

/// Where a ray enters a box.
fn enters(o: Vec3, d: Vec3, lo: Vec3, hi: Vec3) -> Option<f32> {
    let (a, b) = ((lo - o) / d, (hi - o) / d);
    let (near, far) = (a.min(b).max_element().max(0.0), a.max(b).min_element());
    (near <= far).then_some(near)
}

impl Work {
    /// The piece that a ray, in the vehicle's own space, meets first.
    fn pick(&self, o: Vec3, d: Vec3) -> Option<u32> {
        let b = &self.it.bench;
        let places = self.shop.places(b);
        let mut best = (REACH, None);
        let mut near: Vec<(f32, usize)> = b.parts.iter().zip(&places).enumerate().filter_map(|(k, (p, at))| Some((enters(o, d, p.lo + *at - 0.01, p.hi + *at + 0.01)?, k))).filter(|n| n.0 < REACH).collect();
        near.sort_by(|a, b| a.0.total_cmp(&b.0));
        for (enter, k) in near {
            if enter > best.0 {
                break;
            }
            let from = o - places[k] + self.it.laid[k];
            for p in self.it.look.steps[0].iter().filter(|p| usize::from(p.bone) == k + 1) {
                for t in p.mesh.indices.chunks_exact(3) {
                    let t = [t[0], t[1], t[2]].map(|i| Vec3::from(p.mesh.vertices[i as usize].pos));
                    if let Some(f) = meets(from, d, t) && f < best.0 {
                        best = (f, Some(k as u32));
                    }
                }
            }
        }
        best.1
    }
}

/// The train, for the game.
pub struct IslandTrain {
    rail: Arc<Railway>,
    running: Running,
    /// Where the front was one tick ago.
    was: f32,
    /// Vehicles people can walk in, and which of the train they are.
    cars: Arc<Cars>,
    whole: Vec<usize>,
    looks: Vec<Option<(Option<Arc<Plan>>, Arc<Look>)>>,
    bays: Vec<Look>,
    from: Option<Receiver<News>>,
    /// The player has the regulator, 0..1, and the brake.
    hand: Option<[f32; 2]>,
    /// The vehicle the player stands in or on.
    pub aboard: Option<usize>,
    /// The vehicle that is open, those that were, and one that is being got ready.
    work: Option<Work>,
    opened: HashMap<&'static str, Arc<Opened>>,
    coming: Option<(usize, Receiver<Opened>)>,
    /// It stood at a station when last heard.
    stood: bool,
    /// In it, under its roof.
    pub inside: bool,
}

impl std::fmt::Debug for IslandTrain {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IslandTrain").field("running", &self.running).finish_non_exhaustive()
    }
}

/// What the ride did to whoever is in the train.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Carried {
    pub feet: Vec3,
    /// Turn of the body in the animation convention (0 = +Z, toward +X).
    pub turn: f32,
}

/// How far the near track reaches from the eye.
const NEAR: f32 = 42.0;
/// To these distances each step of detail serves.
const FAR: [f32; 3] = [5.0, 48.0, 260.0];

/// Soft balls of vapour, four beside each other.
static VAPOUR: LazyLock<Texture> = LazyLock::new(|| {
    const N: u32 = 128;
    Arc::new(image::RgbaImage::from_fn(N * 4, N, |x, y| {
        let (k, p) = (x / N, Vec2::new((x % N) as f32 + 0.5, y as f32 + 0.5) / N as f32 * 2.0 - 1.0);
        // knots on knots: the edge curls instead of fading evenly
        let (mut n, mut f, mut a) = (0.0, 2.3f32, 0.5f32);
        for o in 0..5 {
            n += a * crate::noise::perlin(p * f + Vec2::splat(9.0), 40 + k * 8 + o) * 1.6;
            f *= 2.03;
            a *= 0.55;
        }
        let r = p.length();
        let body = (1.0 - r * r + n * 0.62).clamp(0.0, 1.0) * (1.0 - r).clamp(0.0, 0.22) / 0.22;
        let tone = 232.0 + 22.0 * n;
        image::Rgba([tone as u8, tone as u8, tone as u8, (body.powf(1.25) * 255.0) as u8])
    }))
});

impl IslandTrain {
    #[must_use]
    pub fn new(rail: Arc<Railway>) -> Self {
        let (tell, from) = std::sync::mpsc::channel();
        let r = rail.clone();
        let spawned = std::thread::Builder::new().name("train".into()).spawn(move || work(&r, &tell));
        if let Err(e) = &spawned {
            crate::load_log::note(&format!("[train] {e}"));
        }
        let running = Running::new(Pace { top: 17.0, ..Pace::express() }, rail.stops());
        Self { was: running.s, running, cars: Arc::default(), whole: vec![], looks: vec![None; rail.train.stock.len()], bays: vec![], from: spawned.is_ok().then_some(from), hand: None, aboard: None, inside: false, stood: true, work: None, opened: HashMap::new(), coming: None, rail }
    }

    /// Takes what has got ready; `wait` for all of it (scripts and tests).
    pub fn fetch(&mut self, wait: bool) {
        while let Some(from) = &self.from {
            let news = if wait { from.recv().map_err(|_| TryRecvError::Disconnected) } else { from.try_recv() };
            match news {
                Ok(News::Bays(b)) => self.bays = b,
                Ok(News::Car(i, plan, look)) => self.looks[i] = Some((plan, look)),
                Err(TryRecvError::Empty) => return,
                Err(TryRecvError::Disconnected) => self.from = None,
            }
        }
        if self.whole.is_empty() && self.ready() {
            let plans: Vec<(usize, Arc<Plan>)> = self.looks.iter().enumerate().filter_map(|(i, l)| Some((i, l.as_ref()?.0.clone()?))).collect();
            self.whole = plans.iter().map(|p| p.0).collect();
            self.cars = Arc::new(Cars::new(plans.into_iter().map(|p| p.1)));
            self.stand();
        }
    }

    #[must_use]
    pub fn ready(&self) -> bool {
        self.looks.iter().all(Option::is_some)
    }

    /// The cars as they stand, for [`super::world::IslandWorld::with_cars`].
    #[must_use]
    pub fn cars(&self) -> Option<Arc<Cars>> {
        (!self.whole.is_empty()).then(|| self.cars.clone())
    }

    fn stand(&mut self) {
        let all = self.rail.train.running(&self.rail.line, &self.running);
        let cars = Arc::make_mut(&mut self.cars);
        for (c, i) in cars.cars.iter_mut().zip(&self.whole) {
            c.at = all[*i].at;
        }
    }

    /// Runs the train for `dt` seconds. `feet` are the player's when on foot; the answer is where
    /// the train has taken them. `stick` drives while the player has the regulator.
    pub fn step(&mut self, feet: Option<Vec3>, stick: f32, dt: f32) -> Option<Carried> {
        self.fetch(false);
        if self.whole.is_empty() {
            return None;
        }
        let on = feet.and_then(|p| Some((self.cars.on(p)?, p)));
        self.aboard = on.map(|o| self.whole[o.0]);
        self.inside = on.is_some_and(|(i, p)| {
            let c = &self.cars.cars[i];
            c.at.inverse().transform_point3(p).y < c.plan.floor + 1.9
        });
        if on.is_none() {
            self.hand = None;
        }
        let driver = match &mut self.hand {
            Some([regulator, brake]) => {
                *regulator = (*regulator + stick.max(0.0) * dt * 0.8 - (-stick).max(0.0) * dt * 2.5).clamp(0.0, 1.0);
                *brake = if stick < -0.1 { (*brake + dt * 0.7).min(1.0) } else { (*brake - dt * 1.5).max(0.0) };
                Driver::Hand { regulator: *regulator, brake: *brake }
            }
            None => Driver::Itself,
        };
        let from = on.map(|o| self.cars.cars[o.0].at);
        if self.work.is_some() || self.coming.is_some() {
            // it waits, doors shut, until everything is back in its place
            self.running.wait = self.running.wait.map(|w| w.clamp(HOLD - 0.1, HOLD));
        }
        self.was = self.running.s;
        self.running.step(&self.rail.line, driver, dt);
        self.stand();
        let carried = on.zip(from).map(|((i, p), from)| {
            let (feet, turn) = Cars::carry(&from, &self.cars.cars[i].at, p);
            Carried { feet, turn }
        });
        let people: Vec<Vec3> = carried.map(|c| c.feet).or(feet).into_iter().collect();
        Arc::make_mut(&mut self.cars).work_doors(self.running.doors, &people, dt);
        carried
    }

    /// How far `feet` are from vehicle `i`.
    fn off(&self, i: usize, at: &Affine3A, feet: Vec3) -> f32 {
        let Some((_, l)) = &self.looks[i] else { return f32::MAX };
        let e = at.inverse().transform_point3(feet) - Vec3::Z * l.mid;
        if e.y.abs() > 6.0 { f32::MAX } else { Vec2::new((e.x.abs() - 1.5).max(0.0), (e.z.abs() - l.half).max(0.0)).length() }
    }

    /// Somebody is taking a vehicle apart.
    #[must_use]
    pub fn at_work(&self) -> bool {
        self.work.is_some()
    }

    /// The vehicle that could be opened by somebody at `feet`.
    fn beside(&self, feet: Vec3) -> Option<usize> {
        if self.aboard.is_some() || self.work.is_some() || self.coming.is_some() || self.running.wait.is_none() || !self.ready() {
            return None;
        }
        let all = self.rail.train.running(&self.rail.line, &self.running);
        all.iter().enumerate().map(|(i, c)| (self.off(i, &c.at, feet), i)).filter(|n| n.0 < BESIDE).min_by(|a, b| a.0.total_cmp(&b.0)).map(|n| n.1)
    }

    /// O: open the vehicle one stands beside, let all of it come apart, or put it together again.
    pub fn open_up(&mut self, feet: Vec3) -> Option<String> {
        if let Some(w) = &mut self.work {
            let off = w.shop.all != Some(true) && !w.shop.off.iter().all(|o| *o);
            w.shop.everything(off);
            return Some(if off { "Everything comes off" } else { "Everything goes back on, then the train leaves" }.into());
        }
        let i = self.beside(feet)?;
        let s = self.rail.train.stock[i];
        if let Some(it) = self.opened.get(kind(s)).cloned() {
            return Some(self.begin(i, it));
        }
        let (tell, from) = std::sync::mpsc::channel();
        // whoever asked may have walked away
        std::thread::Builder::new().name("train open".into()).spawn(move || drop(tell.send(opened(s)))).ok()?;
        self.coming = Some((i, from));
        Some(format!("The fitters are getting ready to open the {}. The first time takes a minute", title(s)))
    }

    fn begin(&mut self, car: usize, it: Arc<Opened>) -> String {
        let n = it.bench.parts.len();
        self.work = Some(Work { car, shop: Shop::new(&it.bench), it, aim: None, before: 0, goal: None, held: 0.0, ticks: 0 });
        format!("The {} is open to you, all {n} pieces of it. E takes off what you look at, hold it to get there faster, O everything", title(self.rail.train.stock[car]))
    }

    /// Moves the pieces of an open vehicle. `eye` and `look` say what the player points at.
    /// Something to tell the player comes back.
    pub fn fit(&mut self, feet: Vec3, eye: Vec3, look: Vec3, wait: bool, dt: f32) -> Option<String> {
        let mut say = None;
        if let Some((i, from)) = &self.coming {
            let got = if wait { from.recv().map_err(|_| TryRecvError::Disconnected) } else { from.try_recv() };
            match got {
                Ok(o) => {
                    let (i, o) = (*i, Arc::new(o));
                    self.opened.insert(kind(self.rail.train.stock[i]), o.clone());
                    self.coming = None;
                    say = Some(self.begin(i, o));
                }
                Err(TryRecvError::Empty) => {}
                Err(TryRecvError::Disconnected) => self.coming = None,
            }
        }
        let car = self.work.as_ref()?.car;
        let at = self.rail.train.running(&self.rail.line, &self.running)[car].at;
        let far = self.off(car, &at, feet);
        let w = self.work.as_mut()?;
        w.shop.step(&w.it.bench, dt);
        if far > GONE && w.shop.all != Some(false) {
            w.shop.everything(false);
        }
        if w.shop.whole() && w.shop.all.is_none() && far > BESIDE * 1.5 {
            self.work = None;
            return say;
        }
        w.ticks += 1;
        let own = at.inverse();
        let aim = if w.ticks % 8 != 0 { w.aim } else if far < REACH { w.pick(own.transform_point3(eye), own.transform_vector3(look).normalize_or(Vec3::Z)) } else { None };
        w.held = if aim == w.aim { w.held + dt } else { 0.0 };
        w.aim = aim;
        if w.ticks % 8 == 0 {
            w.before = aim.filter(|k| !w.shop.off[*k as usize]).map_or(0, |k| w.shop.before(&w.it.bench, k));
        }
        say
    }

    /// E on a piece: off, or back on. What is in its way goes first, one piece at a time.
    pub fn turn(&mut self) -> Option<String> {
        let w = self.work.as_mut()?;
        let aim = w.aim?;
        w.goal = Some((aim, !w.shop.off[aim as usize], 0.0));
        w.turn(aim)
    }

    /// E is held or not: one piece after the other goes until the one it was pressed on has gone.
    pub fn hold(&mut self, held: bool, dt: f32) -> Option<String> {
        const FIRST: f32 = 0.45;
        const NEXT: f32 = 0.06;
        let w = self.work.as_mut()?;
        w.goal = w.goal.filter(|g| held && w.shop.off[g.0 as usize] != g.1);
        let (k, off, t) = w.goal?;
        let due = t + dt >= FIRST;
        w.goal = Some((k, off, if due { FIRST - NEXT } else { t + dt }));
        if due { w.turn(k) } else { None }
    }

    /// Speed of the train over the ground.
    #[must_use]
    pub fn velocity(&self) -> Vec3 {
        let s = self.running.s;
        (self.rail.line.point(s + 0.5) - self.rail.line.point(s - 0.5)).normalize_or_zero() * self.running.speed
    }

    /// Whether the player stands at the controls with the train in hand.
    #[must_use]
    pub fn driven(&self) -> bool {
        self.hand.is_some()
    }

    /// Whether `feet` are beside the steps of the engine's cab.
    fn at_cab(&self, feet: Vec3) -> bool {
        self.whole.first() == Some(&0) && {
            let q = self.cars.cars[0].at.inverse().transform_point3(feet);
            (q.z + 9.8).abs() < 1.8 && q.x.abs() < 3.6 && q.y > -2.0 && q.y < 2.2
        }
    }

    /// How much wider the eye opens where the player stands: a cab has little window for its size.
    #[must_use]
    pub fn dusk(&self) -> f32 {
        match (self.inside, self.aboard) {
            (true, Some(0)) => 2.5,
            (true, _) => 1.15,
            _ => 1.0,
        }
    }

    /// The ground beside the steps of the cab, on the platform's side.
    #[must_use]
    pub fn cab_step(&self) -> Option<Vec3> {
        Some(self.cars.cars.first()?.at.transform_point3(Vec3::new(-2.0, 0.9, -9.8)))
    }

    /// F: climb onto the engine and take the regulator, or climb down. `None` when there is no
    /// engine at hand.
    pub fn climb(&mut self, feet: Vec3, ground: impl Fn(Vec3) -> f32) -> Option<(&'static str, Option<(Vec3, f32)>)> {
        if self.aboard == Some(0) {
            if self.running.speed > 1.5 {
                return Some(("Too fast to climb down", None));
            }
            let at = self.cars.cars[0].at;
            let own = at.inverse().transform_point3(feet);
            // on the side one stands; platforms are on the right
            let side = if own.x > 0.4 { 1.0 } else { -1.0 };
            let p = at.transform_point3(Vec3::new(side * 2.0, 1.3, -9.8));
            self.hand = None;
            self.aboard = None;
            let out = at.transform_vector3(Vec3::X * side);
            return Some(("Down from the engine", Some((p.with_y(ground(p)), out.x.atan2(out.z)))));
        }
        if self.aboard.is_some() || !self.at_cab(feet) {
            return None;
        }
        if self.work.is_some() || self.coming.is_some() {
            return Some(("The fitters are at work on the train", None));
        }
        if self.running.speed > 1.5 {
            return Some(("The train is moving too fast to climb on", None));
        }
        let c = &self.cars.cars[0];
        // the free place nearest to the driver's
        let free = |q: Vec2| c.plan.holds(q) && c.plan.push_out(q, 0.2, &c.open) == Vec2::ZERO;
        let want = Vec2::new(0.60, -10.40);
        let spot = (0..24 * 14).map(|k| Vec2::new((k % 24) as f32 * 0.1 - 1.15, -10.6 + (k / 24) as f32 * 0.1)).filter(|q| free(*q)).min_by(|a, b| a.distance(want).total_cmp(&b.distance(want)))?;
        let p = c.at.transform_point3(Vec3::new(spot.x, cab::FLOOR, spot.y));
        let ahead = c.at.matrix3.z_axis;
        self.hand = Some([0.0, 0.0]);
        self.aboard = Some(0);
        Some(("At the regulator: W steam, S brake, E lets it drive itself, F climb down", Some((p, ahead.x.atan2(ahead.z)))))
    }

    /// E: take or leave the regulator, or ask on the platform when the train comes.
    pub fn ask(&mut self, feet: Vec3) -> Option<String> {
        if self.whole.is_empty() {
            return None;
        }
        if self.aboard == Some(0) {
            self.hand = if self.hand.is_some() { None } else { Some([0.0, 0.0]) };
            return Some(if self.driven() { "You have the regulator: W steam, S brake" } else { "The driver takes over" }.into());
        }
        let r = &self.running;
        let l = self.rail.line.len();
        if self.aboard.is_some() {
            let next = &self.rail.stations[r.next % self.rail.stations.len()];
            return Some(if r.wait.is_some() { format!("This is {}", next.name) } else { format!("Next stop: {}", next.name) });
        }
        let (k, st) = self.rail.stations.iter().enumerate().find(|(_, s)| self.rail.line.point(s.middle()).distance(feet) < (s.to - s.from) * 0.5 + 12.0)?;
        if r.next == k && let Some(w) = r.wait {
            return Some(format!("{}: the express leaves in {w:.0} seconds", st.name));
        }
        // stops on the way there stand as long as they always do
        let way = (r.stops[k].at - r.s).rem_euclid(l);
        let stands: f32 = r.wait.unwrap_or(0.0) + r.stops.iter().enumerate().filter(|(i, s)| *i != k && (s.at - r.s).rem_euclid(l) < way && !(r.wait.is_some() && *i == r.next)).map(|(_, s)| s.dwell).sum::<f32>();
        let t = way / (r.pace.top * 0.85) + 12.0 + stands;
        let when = if t > 75.0 { format!("{:.0} minutes", (t / 60.0).max(1.0).ceil()) } else { format!("{:.0} seconds", (t / 5.0).ceil() * 5.0) };
        Some(format!("{}: the express comes in about {when}", st.name))
    }

    /// What can be done here, for the screen.
    #[must_use]
    pub fn hint(&self, feet: Vec3) -> Option<String> {
        if let Some(w) = &self.work {
            let k = w.aim? as usize;
            let name = say(&w.it.bench.parts[k].name);
            return Some(match w.before {
                _ if w.shop.off[k] => format!("E  Put back the {name}"),
                0 => format!("E  Take off the {name}"),
                n => format!("E  Take off the {name}, {n} more before it"),
            });
        }
        let climb = self.aboard.is_none() && self.running.speed < 1.5 && self.coming.is_none() && self.at_cab(feet);
        let open = self.beside(feet).map(|i| format!("O  Open up the {}", title(self.rail.train.stock[i])));
        let all: Vec<String> = climb.then(|| "F  Climb onto the engine".to_string()).into_iter().chain(open).collect();
        (!all.is_empty()).then(|| all.join("     "))
    }

    /// Regulator, brake and speed while the player drives.
    #[must_use]
    pub fn gauges(&self) -> Option<[f32; 3]> {
        self.hand.map(|[r, b]| [r, b, self.running.speed])
    }

    /// What `ears` hear of the train, and whether the whistle goes: it is leaving a station.
    pub fn sound(&mut self, ears: Vec3) -> Option<(foreplay_audio::TrainTelemetry, bool)> {
        if self.whole.is_empty() {
            return None;
        }
        let r = &self.running;
        let stands = r.wait.is_some();
        let leaves = std::mem::replace(&mut self.stood, stands) && !stands;
        let line = &self.rail.line;
        let long = self.rail.train.len();
        // the car at one's elbow
        let near = (0..=(long / 6.0) as usize).map(|k| line.point(r.s - k as f32 * 6.0)).min_by(|a, b| a.distance_squared(ears).total_cmp(&b.distance_squared(ears)))?;
        let wheel = engine::EngineSpec::moire().gear.driver_radius;
        let tel = foreplay_audio::TrainTelemetry {
            chimney: line.point(r.s - engine::CHIMNEY) + Vec3::Y * 4.3,
            near,
            speed: r.speed,
            effort: (r.effort / r.pace.pull).clamp(0.0, 1.0),
            beat_m: wheel * std::f32::consts::FRAC_PI_2,
            rail_m: self.rail.track.rail_length,
            // the cab is open to its own chimney
            inside: self.inside && self.aboard != Some(0),
        };
        Some((tel, leaves))
    }

    /// Where a passenger starts: the platform of the first station, or inside a car: `train` is
    /// the saloon, `dining` the dining car, `sleeping` a room of a sleeping car.
    #[must_use]
    pub fn start(&self, spawn: &str) -> Option<(Vec3, f32)> {
        let car: Option<(fn(&Stock) -> bool, f32)> = match spawn {
            "train" => Some((|s| *s == Stock::Saloon, 0.0)),
            "dining" => Some((|s| *s == Stock::Dining, -0.18)),
            "sleeping" => Some((|s| matches!(s, Stock::Sleeping(_)), 0.35)),
            _ => None,
        };
        if let Some((is, x)) = car {
            let i = self.rail.train.stock.iter().position(is)?;
            let c = &self.cars.cars[self.whole.iter().position(|w| *w == i)?];
            let free = |q: Vec2| c.plan.push_out(q, 0.28, &c.open) == Vec2::ZERO;
            let q = (0..80).map(|k| Vec2::new(x, -4.0 + k as f32 * 0.1)).find(|q| free(*q))?;
            let z = c.at.matrix3.z_axis;
            return Some((c.at.transform_point3(Vec3::new(q.x, c.plan.floor, q.y)), z.x.atan2(z.z)));
        }
        let st = self.rail.stations.first()?;
        // across from a door
        let sides = self.cars.cars.iter().flat_map(|c| c.plan.doors.iter().filter(|d| d.way == Way::Side(false)).map(|d| c.at.transform_point3(Vec3::new(d.lo.x, 0.0, (d.lo.y + d.hi.y) * 0.5))));
        let s = sides.filter_map(|p| self.rail.beside(Vec2::new(p.x, p.z), 6.0)).map(|b| b.0).min_by(|a, b| (a - st.middle()).abs().total_cmp(&(b - st.middle()).abs())).unwrap_or(st.middle());
        let p = railway::place(&self.rail.line, -4.4, railway::platform(st, s) + 0.02, s);
        let d = self.rail.line.point(s) - p;
        Some((p, d.x.atan2(d.z)))
    }

    /// Everything of the railway that moves, and the track close to `eye`; `alpha` between the
    /// last tick and this one. With `wait` nothing is left out because it is still on its way.
    pub fn draws(&self, eye: Vec3, alpha: f32, wind: Vec3, wait: bool, out: &mut Vec<TexturedDraw>) {
        let mut put = |p: &Part, l: &Look, model: Mat4| {
            let [albedo, bend, shine] = &l.pages[p.page as usize];
            out.push(TexturedDraw { skin: None, mesh: p.mesh.clone(), model, albedo: albedo.clone(), normal: Some(bend.clone()), metal_rough: Some(shine.clone()), blend: p.clear, wet: 0.0 });
        };
        if let Some((s, _)) = self.rail.beside(Vec2::new(eye.x, eye.z), NEAR) && !self.bays.is_empty() {
            for (v, at) in bays(&self.rail.track, &self.rail.line, s - NEAR, s + NEAR, VARIANTS) {
                let l = &self.bays[v as usize];
                l.steps[0].iter().for_each(|p| put(p, l, Mat4::from(at)));
            }
        }
        if self.whole.is_empty() {
            return;
        }
        let line = &self.rail.line;
        let mut now = self.running.clone();
        let gone = if line.is_round() { (now.s - self.was + line.len() * 0.5).rem_euclid(line.len()) - line.len() * 0.5 } else { now.s - self.was };
        now.s -= gone * (1.0 - alpha);
        let cars = self.rail.train.running(line, &now);
        let far: Vec<f32> = cars.iter().zip(&self.looks).map(|(c, l)| l.as_ref().map_or(f32::MAX, |(_, l)| {
            let e = c.at.inverse().transform_point3(eye) - Vec3::Z * l.mid;
            Vec3::new((e.x.abs() - 1.5).max(0.0), (e.y - 4.0).max(0.0), (e.z.abs() - l.half).max(0.0)).length()
        })).collect();
        for (i, c) in cars.iter().enumerate() {
            let Some((_, l)) = &self.looks[i] else { continue };
            let step = FAR.iter().position(|f| far[i] < *f).unwrap_or(FAR.len());
            if let Some(w) = self.work.as_ref().filter(|w| w.car == i && (w.aim.is_some() || !w.shop.whole())) {
                let mut places = w.shop.places(&w.it.bench);
                if let Some(k) = w.aim.map(|k| k as usize) {
                    // it stirs under one's eyes
                    places[k] += w.it.bench.parts[k].away.normalize_or(Vec3::Y) * 0.012 * (1.0 - (w.held * 7.0).cos());
                }
                let pose = poses(&w.it.laid, &places);
                for p in &w.it.look.steps[step.saturating_sub(1)] {
                    put(p, &w.it.look, Mat4::from(c.at * pose[usize::from(p.bone)]));
                }
                continue;
            }
            let open = self.whole.iter().position(|w| *w == i).map(|k| &self.cars.cars[k].open);
            // vehicles that share a look share its finest step
            let nearest = (0..far.len()).filter(|k| self.looks[*k].as_ref().is_some_and(|o| Arc::ptr_eq(&o.1, l))).map(|k| far[k]).fold(f32::MAX, f32::min);
            let close = l.close(nearest, wait && step == 0);
            let parts = match (step, &close) {
                (0, Some(p)) => p.as_slice(),
                (0, None) if l.fine.is_some() => &l.steps[1],
                _ => &l.steps[step],
            };
            for p in parts {
                let bone = p.bone as usize;
                let own = match l.doors.iter().position(|d| usize::from(d.bone) == bone) {
                    Some(k) => l.doors[k].moved(open.map_or(0.0, |o| o[k])),
                    None => c.pose.get(bone).copied().unwrap_or_default(),
                };
                put(p, l, Mat4::from(c.at * own));
            }
        }
        // an engine in pieces has no fire
        if self.work.as_ref().is_some_and(|w| self.rail.train.stock[w.car] == Stock::Engine && !w.shop.whole()) {
            return;
        }
        // smoke, farthest first
        let effort = (now.effort / now.pace.pull).clamp(0.0, 1.0);
        let w = Working { speed: now.speed, effort: effort.max(0.12), coal: 0.45, cocks: now.speed < 3.0 && effort > 0.05, wind };
        let mut all = puffs(line, now.s, &w);
        all.sort_by(|a, b| b.at.distance_squared(eye).total_cmp(&a.at.distance_squared(eye)));
        let mut m = Mesh::new();
        for p in &all {
            let to = eye - p.at;
            let far = to.length();
            let see = (1.0 - (-p.thick * p.radius * 1.5).exp()) * ((far - p.radius * 0.4) / (p.radius * 0.8 + 0.6)).clamp(0.0, 1.0);
            if see < 0.004 {
                continue;
            }
            let ahead = to / far.max(1e-3);
            let right = Vec3::Y.cross(ahead).normalize_or(Vec3::X);
            let up = ahead.cross(right);
            let turn = Vec2::from_angle((p.seed % 6283) as f32 * 0.001);
            let (right, up) = (right * turn.x + up * turn.y, up * turn.x - right * turn.y);
            let k = (p.seed >> 7) % 4;
            let c = 0.05 + 0.80 * p.white;
            let first = m.vertices.len() as u32;
            for (x, y) in [(-1.0f32, -1.0f32), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                let side = right * x + up * y;
                m.vertices.push(Vertex {
                    pos: (p.at + side * p.radius * 1.35).to_array(),
                    // round enough for the sun to find one side
                    normal: (ahead * 0.55 + side * 0.5 + Vec3::Y * 0.35).normalize().to_array(),
                    uv: [(k as f32 + 0.5 + x * 0.496) * 0.25, 0.5 - y * 0.496],
                    color: [c, c, c * 1.01, see],
                    mat: mat::FABRIC,
                    aux: 0.0,
                    wind: 1.0,
                    ao: 1.0,
                });
            }
            m.indices.extend([0, 1, 2, 0, 2, 3].map(|i| first + i));
        }
        if !m.indices.is_empty() {
            out.push(TexturedDraw { skin: None, mesh: Arc::new(m), model: Mat4::IDENTITY, albedo: VAPOUR.clone(), normal: None, metal_rough: None, blend: true, wet: 0.0 });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The game's own rules without the carriages' looks: plans only.
    fn train() -> IslandTrain {
        let lay = crate::launch::level_layout("trail-island");
        let rail = lay.railway.clone().expect("a railway");
        let running = Running::new(Pace { top: 17.0, ..Pace::express() }, rail.stops());
        let bare = Arc::new(Look { pages: vec![], steps: vec![vec![]; 4], half: 10.0, mid: 0.0, doors: vec![], fine: None, close: Mutex::default() });
        let looks = rail.train.stock.iter().map(|s| Some((s.plan(&s.build()).map(Arc::new), bare.clone()))).collect();
        let mut t = IslandTrain { was: running.s, running, cars: Arc::default(), whole: vec![], looks, bays: vec![], from: None, hand: None, aboard: None, inside: false, stood: true, work: None, opened: HashMap::new(), coming: None, rail };
        t.fetch(false);
        t
    }

    #[test]
    fn the_tender_is_opened_on_the_platform_and_the_train_waits() {
        const DT: f32 = 1.0 / 30.0;
        let mut t = train();
        // a tender is half as long as a carriage
        let bare = t.looks[1].as_ref().expect("a look").1.clone();
        t.looks[1] = Some((None, Arc::new(Look { pages: vec![], steps: vec![vec![]; 4], half: 3.7, mid: -3.6, doors: vec![], fine: None, close: Mutex::new(std::mem::take(&mut bare.close.lock().expect("no panic"))) })));
        let at = t.rail.train.running(&t.rail.line, &t.running)[1].at;
        let feet = at.transform_point3(Vec3::new(-3.0, 0.9, -3.6));
        let (eye, look) = (feet + Vec3::Y * 1.0, at.transform_vector3(Vec3::X));
        assert!(t.hint(feet).is_some_and(|h| h.contains("tender")));
        assert!(t.open_up(feet).is_some());
        assert!(t.fit(feet, eye, look, true, DT).is_some_and(|s| s.contains("open to you")));
        for _ in 0..16 {
            t.fit(feet, eye, look, true, DT);
        }
        let hint = t.hint(feet).expect("something to take off");
        assert!(hint.contains("Take off"), "{hint}");
        // held long enough, E gets to a piece that others hold
        let deep = { let w = t.work.as_ref().expect("at work"); (0..w.it.bench.parts.len() as u32).max_by_key(|k| w.shop.before(&w.it.bench, *k)).expect("pieces") };
        t.work.as_mut().expect("at work").aim = Some(deep);
        let n = t.work.as_ref().map(|w| w.shop.before(&w.it.bench, deep)).expect("at work");
        assert!(n > 20, "{n}");
        t.turn();
        for _ in 0..30 * 60 {
            t.hold(true, DT);
        }
        let off = |t: &IslandTrain| t.work.as_ref().expect("at work").shop.off.iter().filter(|o| **o).count();
        assert_eq!(off(&t), n + 1);
        // it waits for as long as it is open; O takes off what is left
        let s = t.running.s;
        t.open_up(feet);
        for k in 0..30 * 110 {
            t.step(Some(feet), 0.0, DT);
            t.fit(feet, eye, look, true, DT);
            if k == 30 * 40 {
                assert!(t.work.as_ref().is_some_and(|w| w.shop.off.iter().all(|o| *o)), "all of it came off");
                t.open_up(feet);
            }
        }
        assert!((t.running.s - s).abs() < 0.01, "it left with its tender open");
        // whole again and left alone, it goes
        let away = feet + at.transform_vector3(Vec3::NEG_X) * 20.0;
        for _ in 0..30 * 12 {
            t.step(Some(away), 0.0, DT);
            t.fit(away, eye, look, true, DT);
        }
        assert!(t.work.is_none() && t.running.s > s + 1.0, "it never left");
    }

    #[test]
    fn a_passenger_rides_to_the_next_station_and_the_engine_can_be_driven() {
        let mut t = train();
        let (mut p, _) = t.start("train").expect("a place in the saloon");
        let own = |t: &IslandTrain, p: Vec3| t.cars.cars.iter().map(|c| c.at.inverse().transform_point3(p)).min_by(|a, b| a.length().total_cmp(&b.length())).expect("cars");
        let seat = own(&t, p);
        let (mut top, mut stood) = (0.0f32, false);
        let mut n = 0;
        loop {
            let c = t.step(Some(p), 0.0, 1.0 / 120.0).expect("still aboard");
            p = c.feet;
            top = top.max(t.running.speed);
            n += 1;
            if t.running.next == 1 && t.running.wait.is_some() {
                stood = true;
                break;
            }
            if n > 120 * 400 {
                break;
            }
        }
        assert!(stood, "never came to the second station");
        assert!(top > 12.0, "only {top} m/s");
        assert!(own(&t, p).distance(seat) < 0.02, "slid {}", own(&t, p).distance(seat));
        // the doors open on the platform's side, and one steps out level with the platform
        let st = &t.rail.stations[1];
        assert!(t.rail.line.point(st.middle()).distance(p) < (st.to - st.from) * 0.5 + 5.0);

        t.step(None, 0.0, 1.0 / 120.0);
        // onto the engine from the ground, away, and to a stand again
        let at = t.cars.cars[0].at;
        let (feet, _) = t.climb(at.transform_point3(Vec3::new(-2.2, 0.9, -9.8)), |p| p.y).expect("beside the cab").1.expect("a place in the cab");
        let mut p = feet;
        assert!(t.driven());
        for _ in 0..120 * 40 {
            p = t.step(Some(p), 1.0, 1.0 / 120.0).expect("on the footplate").feet;
        }
        assert!(t.running.speed > 5.0, "{} m/s after 40 s of steam", t.running.speed);
        assert!(matches!(t.climb(p, |p| p.y), Some((_, None))), "nobody climbs down at speed");
        for _ in 0..120 * 40 {
            p = t.step(Some(p), -1.0, 1.0 / 120.0).expect("on the footplate").feet;
        }
        assert!(t.running.speed < 0.01, "{} m/s after braking", t.running.speed);
        assert!(matches!(t.climb(p, |p| p.y), Some((_, Some(_)))));
    }
}
