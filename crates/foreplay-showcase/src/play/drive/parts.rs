//! The cars made of all their real parts (`foreplay-crumple`): getting them ready, parking them,
//! and drawing them as they stand, bent or whole.
//!
//! Working a car out takes some ten seconds, so that is done once, beside the game, and kept in a
//! file; the cars appear on the shoulder of the coast road as they get ready.

mod afar;

use self::afar::{Afar, Kept, rubber};
use super::airbag::{self, Bag};
use super::cracks::{self, Web};
use super::{Garage, spot_on};
use crate::layout::{Layout, RoadKind};
use crate::mesh::{Mesh, Vertex, mat};
use crate::play::{Texture, TexturedDraw};
use bevy_math::{Mat4, Quat, Vec3};
use foreplay_crumple::cycles::{CYCLES, Goes, Stand};
pub use self::afar::{DENTS, Shelf, looks};
pub(in crate::play) use self::afar::WHOLE;
use foreplay_crumple::kit::{Car, Finish, Trim};
use foreplay_crumple::afar::Far;
use foreplay_crumple::live::{Pattern, Scrap, Skin};
use foreplay_crumple::{CARS, live};
use foreplay_gameplay::vehicle::seat;
use foreplay_gameplay::vehicle::shell::Shell;
use foreplay_gameplay::{Vehicle, VehicleArchetype, WorldQuery};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, Sender, TryRecvError};
use std::collections::HashMap;
use std::sync::{Arc, LazyLock, Mutex, Weak};

const NAME: &str = "car-";

/// `FP_CACHE_DIR` names another folder; none is used without a home.
pub(in crate::play) fn folder() -> Option<PathBuf> {
    let var = |n: &str| std::env::var_os(n).filter(|v| !v.is_empty()).map(PathBuf::from);
    var("FP_CACHE_DIR").or_else(|| {
        let own = if cfg!(target_os = "macos") {
            var("HOME").map(|h| h.join("Library/Caches"))
        } else if cfg!(windows) {
            var("LOCALAPPDATA")
        } else {
            var("XDG_CACHE_HOME").or_else(|| var("HOME").map(|h| h.join(".cache")))
        };
        own.map(|d| d.join("foreplay"))
    })
}

/// Write beside the file and move it into place, so that nobody reads half of
/// it. Older files whose names begin with `own` go.
pub(in crate::play) fn keep(dir: &Path, own: &str, file: &Path, bytes: &[u8]) -> std::io::Result<()> {
    std::fs::create_dir_all(dir)?;
    let part = file.with_extension(format!("part{}", std::process::id()));
    std::fs::write(&part, bytes)?;
    std::fs::rename(&part, file)?;
    // the ones made by older code
    for e in std::fs::read_dir(dir)?.flatten() {
        if e.path() != file && e.path().extension().is_some_and(|x| x == "bin") && e.file_name().to_string_lossy().starts_with(own) {
            std::fs::remove_file(e.path())?;
        }
    }
    Ok(())
}

/// The cars made of parts, then the two-wheelers.
fn made(k: usize) -> &'static Car {
    CARS.get(k).unwrap_or_else(|| &CYCLES[k - CARS.len()].car)
}

/// Read a car from its file, or work it out and write the file.
fn ready(k: usize) -> Pattern {
    let car = made(k);
    let dir = folder();
    let file = dir.as_ref().map(|d| d.join(format!("{NAME}{}-{:016x}.bin", car.name, live::key())));
    if let Some(p) = file.as_ref().and_then(|f| std::fs::read(f).ok()).and_then(|b| Pattern::from_bytes(&b)) {
        return p;
    }
    let p = Pattern::new(car);
    if let (Some(d), Some(f)) = (&dir, &file)
        && let Err(e) = keep(d, &format!("{NAME}{}-", car.name), f, &p.to_bytes())
    {
        eprintln!("parts: {} not kept in {}: {e}", car.name, f.display());
    }
    p
}

/// The same with its lighter ones for looking at from further off.
fn ready_afar(k: usize) -> (Arc<Pattern>, Arc<Afar>) {
    let p = ready(k);
    let light = Afar::new(&p, Shell::origin_of(&p), k >= CARS.len());
    (Arc::new(p), Arc::new(light))
}

/// The car of that name in [`CARS`], made of all its parts, standing there. The first time it is
/// worked out, which takes a while.
///
/// # Panics
/// When there is no such car.
pub(crate) fn of_parts(name: &str, at: Vec3, yaw: f32, world: &dyn WorldQuery) -> Vehicle {
    let k = CARS.iter().position(|c| c.name == name).unwrap_or_else(|| panic!("no car {name}"));
    Vehicle::from_parts(Arc::new(ready(k)), at, yaw, world)
}

/// A parking place, and which car ([`made`]) belongs there.
#[derive(Clone, Copy, Debug)]
struct Spot {
    at: Vec3,
    yaw: f32,
    car: usize,
    asked: bool,
    /// It is for a driver in traffic, by this number.
    driver: Option<usize>,
    /// It takes the place of this car of the garage, a plain rig that waited here.
    instead: Option<usize>,
}

/// Cars that are fetched, or worked out the first time, when the player comes near their place.
pub struct Coming {
    ask: Sender<usize>,
    /// Locked only so that the garage can be looked at from several threads.
    from: Mutex<Receiver<(usize, Arc<Pattern>, Arc<Afar>)>>,
    spots: Vec<Spot>,
    /// Cars that have come for the traffic: whose, and which in the garage.
    driven: Vec<(usize, usize)>,
}

/// How near the player has to come before a car is fetched, metres.
const FETCH: f32 = 260.0;
/// Cars parked together by the harbour, in each group further on, and road points between groups.
const FIRST: usize = 8;
const GROUP: usize = 4;
const APART: usize = 14;

/// What a bus or a truck needs beyond the room of a car, metres to each end.
fn extra(car: usize) -> f32 {
    if made(car).weighs > 3500.0 { 3.5 } else { 0.0 }
}

/// A thread beside the game that gets one car after another ready.
fn order(spots: Vec<Spot>) -> std::io::Result<Coming> {
    let (ask, asked) = std::sync::mpsc::channel();
    let (to, from) = std::sync::mpsc::channel();
    std::thread::Builder::new().name("parts".into()).spawn(move || {
        let work = || {
            // cars of one kind share what never changes
            let mut about: HashMap<usize, (Weak<Pattern>, Weak<Afar>)> = HashMap::new();
            for k in asked {
                let (p, light) = about.get(&k).and_then(|(p, a)| Some((p.upgrade()?, a.upgrade()?))).unwrap_or_else(|| ready_afar(k));
                about.insert(k, (Arc::downgrade(&p), Arc::downgrade(&light)));
                if to.send((k, p, light)).is_err() {
                    return;
                }
            }
        };
        // leave the other cores to the game
        match rayon::ThreadPoolBuilder::new().num_threads(2).build() {
            Ok(pool) => pool.install(work),
            Err(_) => work(),
        }
    })?;
    Ok(Coming { ask, from: Mutex::new(from), spots, driven: vec![] })
}

/// Free places for these cars on the shoulder of the coast road: a row near the harbour, then small
/// groups all the way round.
fn spots(lay: &Layout, world: &dyn WorldQuery, parked: &[Vehicle], which: &[usize]) -> Vec<Spot> {
    let Some(ring) = lay.roads.iter().filter(|r| matches!(r.kind, RoadKind::Asphalt)).max_by_key(|r| r.pts.len()) else { return vec![] };
    let n = ring.pts.len();
    let near = ring.pts.iter().enumerate().min_by(|a, b| a.1.distance(lay.harbor.plaza).total_cmp(&b.1.distance(lay.harbor.plaza))).map_or(0, |(k, _)| k);
    let mut out: Vec<Spot> = vec![];
    // round once with room between the groups, then again wherever something is still free
    for gap in [APART, 0] {
        let mut k = 0;
        while k < n && out.len() < which.len() {
            let (p, yaw) = spot_on(&ring.pts, near + k, 5.0);
            k += 1;
            let more = extra(which[out.len()]);
            let along = Vec3::new(yaw.sin(), 0.0, yaw.cos()) * more;
            let free = [p - along, p, p + along].iter().all(|q| !world.blocked(Vec3::new(q.x, world.height(q.x, q.z), q.z), 1.6));
            if free && parked.iter().map(|c| (c.pos, 0.0)).chain(out.iter().map(|o| (o.at, extra(o.car)))).all(|(q, m)| q.distance(p) > 9.0 + more + m) {
                out.push(Spot { at: p, yaw, car: which[out.len()], asked: false, driver: None, instead: None });
                if out.len() >= FIRST && (out.len() - FIRST).is_multiple_of(GROUP) {
                    k += gap;
                }
            }
        }
    }
    out
}

/// Places for the two-wheelers: side by side across the road from the cars at the harbour, noses to
/// the road. Those for rough ground wait beside a bike trail, where the land has them.
fn racks(lay: &Layout, world: &dyn WorldQuery, parked: &[Vec3], which: &[usize]) -> Vec<Spot> {
    /// From one to the next, m.
    const STEP: f32 = 1.7;
    let mut out: Vec<Spot> = vec![];
    let (dirt, road): (Vec<usize>, Vec<usize>) = which.iter().partition(|k| {
        let c = &CYCLES[**k - CARS.len()];
        !lay.trails.is_empty() && (c.ways.dirt || c.ways.stand == Stand::None && c.pedalled() && !c.ways.fixed && c.fit.springs == [0.0; 2] && c.fit.seat.y < 0.8)
    });
    let ring = lay.roads.iter().filter(|r| matches!(r.kind, RoadKind::Asphalt)).max_by_key(|r| r.pts.len()).map(|r| &r.pts);
    let trail = lay.trails.iter().filter(|t| t.len() > 8).min_by(|a, b| near(a, lay.harbor.plaza).1.total_cmp(&near(b, lay.harbor.plaza).1));
    for (wanted, line, side, turn) in [(road, ring, -5.2f32, std::f32::consts::FRAC_PI_2), (dirt, trail, 1.6, 0.0)] {
        let Some(line) = line else { continue };
        let along = if turn == 0.0 { 3.0 } else { STEP };
        // the closest point to the harbour, then on from there
        let start = near(line, lay.harbor.plaza).0;
        let (mut k, mut left) = (0, 0.0);
        let mut todo = wanted.into_iter().peekable();
        while let (Some(&car), true) = (todo.peek(), k < line.len()) {
            let (p, yaw) = spot_on(line, start + k, side);
            let long = line[(start + k) % line.len()].distance(line[(start + k + 1) % line.len()]);
            if left > long || long > 40.0 {
                left = (left - long).max(0.0);
                k += 1;
                continue;
            }
            let at = p + Vec3::new(yaw.sin(), 0.0, yaw.cos()) * left;
            left += along;
            let at = at.with_y(world.height(at.x, at.z));
            let even = [Vec3::X, Vec3::NEG_X, Vec3::Z, Vec3::NEG_Z].iter().all(|d| (world.height(at.x + d.x * 0.8, at.z + d.z * 0.8) - at.y).abs() < 0.30);
            let dry = at.y > 0.5 && !world.blocked(at, 0.9);
            if even && dry && parked.iter().all(|q| q.distance(at) > 4.0) && out.iter().all(|o| o.at.distance(at) > 0.9 * STEP) {
                out.push(Spot { at, yaw: yaw + turn, car, asked: false, driver: None, instead: None });
                todo.next();
            }
        }
    }
    out
}

/// The point of a line nearest to `to`, and how far off it is.
fn near(line: &[Vec3], to: Vec3) -> (usize, f32) {
    line.iter().map(|p| p.with_y(to.y).distance(to)).enumerate().min_by(|a, b| a.1.total_cmp(&b.1)).unwrap_or((0, f32::MAX))
}

/// Which way a car faces, as the makers of cars take it.
fn yaw_of(c: &Vehicle) -> f32 {
    let f = c.rot * Vec3::Z;
    f.x.atan2(f.z)
}

impl Garage {
    /// Have the cars made of parts wait along the coast road; each comes when the player is near.
    pub fn order_parts_cars(&mut self, lay: &Layout, world: &dyn WorldQuery) {
        let all: Vec<usize> = (0..CARS.len()).collect();
        let mut places = spots(lay, world, &self.cars, &all);
        let parked: Vec<Vec3> = self.cars.iter().map(|c| c.pos).chain(places.iter().map(|s| s.at)).collect();
        let bikes: Vec<usize> = (CARS.len()..CARS.len() + CYCLES.len()).collect();
        places.extend(racks(lay, world, &parked, &bikes));
        // the plain rigs give way to cars of parts of their own kind
        for (i, c) in self.cars.iter().enumerate() {
            let name = match c.archetype {
                VehicleArchetype::VanguardMuscle => "houndstooth-v2",
                VehicleArchetype::Outlander4x4 => "corduroy",
                _ => ["velvet", "charmeuse-v2"][i % 2],
            };
            if let (true, Some(car)) = (self.model(i).is_none() && c.shell().is_none(), CARS.iter().position(|c| c.name == name)) {
                places.push(Spot { at: c.pos, yaw: yaw_of(c), car, asked: false, driver: None, instead: Some(i) });
            }
        }
        match order(places) {
            Ok(c) => self.coming = Some(c),
            Err(e) => eprintln!("parts: no thread to work the cars out on: {e}"),
        }
    }

    /// Only cars made of parts, waited for: the named ones, or the first seven.
    #[must_use]
    pub fn parts_cars(lay: &Layout, world: &dyn WorldQuery, names: &str) -> Self {
        let mut which: Vec<usize> = names.split(',').filter_map(|n| (0..CARS.len() + CYCLES.len()).find(|k| made(*k).name == n)).collect();
        if which.is_empty() {
            which = (0..CARS.len().min(7)).collect();
        }
        let mut g = Self::new();
        let (cars, bikes): (Vec<usize>, Vec<usize>) = which.into_iter().partition(|k| *k < CARS.len());
        let mut places = spots(lay, world, &[], &cars);
        let parked: Vec<Vec3> = places.iter().map(|s| s.at).collect();
        places.extend(racks(lay, world, &parked, &bikes));
        for s in places {
            let (p, light) = ready_afar(s.car);
            g.afar.put(&p, light);
            g.push(Vehicle::from_parts(p, s.at, s.yaw, world), [1.0; 4]);
        }
        g
    }

    /// Fetch the cars that wait near the player.
    pub fn fetch_near(&mut self, player: Vec3) {
        let Some(c) = &mut self.coming else { return };
        let next = c.spots.iter_mut().filter(|s| !s.asked && s.at.distance(player) < FETCH).min_by(|a, b| a.at.distance(player).total_cmp(&b.at.distance(player)));
        if let Some(s) = next {
            s.asked = c.ask.send(s.car).is_ok();
        }
    }

    /// Have cars made of parts brought to these places on the road for the traffic: ordinary ones
    /// that fit a lane, each time others. False when no such cars can come.
    pub fn order_driven_cars(&mut self, places: &[(Vec3, f32)], seed: u64) -> bool {
        let Some(c) = &mut self.coming else { return false };
        let fits: Vec<usize> = (0..CARS.len()).filter(|k| (700.0..2600.0).contains(&CARS[*k].weighs)).collect();
        for (n, (at, yaw)) in places.iter().enumerate() {
            // steps of a golden cut never come to the same car soon
            let part = (seed.wrapping_add(n as u64) as f64 * 0.618_033_988_75).fract();
            let car = fits[(part * fits.len() as f64) as usize % fits.len()];
            c.spots.push(Spot { at: *at, yaw: *yaw, car, asked: c.ask.send(car).is_ok(), driver: Some(n), instead: None });
        }
        true
    }

    /// Which of those have come since last asked: number of the place, car in the garage.
    pub fn driven_cars(&mut self) -> Vec<(usize, usize)> {
        self.coming.as_mut().map(|c| std::mem::take(&mut c.driven)).unwrap_or_default()
    }

    /// Park what has arrived.
    pub(super) fn receive(&mut self, world: &dyn WorldQuery) {
        let Some(c) = &mut self.coming else { return };
        match c.from.get_mut().unwrap_or_else(std::sync::PoisonError::into_inner).try_recv() {
            Ok((car, p, light)) => {
                self.afar.put(&p, light);
                let Some(k) = c.spots.iter().position(|s| s.asked && s.car == car) else { return };
                let s = c.spots.remove(k);
                if let Some(i) = s.instead {
                    // it may have been driven off meanwhile
                    if self.cars[i].pos.distance(s.at) < 1.5 && self.cars[i].vel.length() < 0.5 {
                        self.cars[i] = Vehicle::from_parts(p, s.at.with_y(world.height(s.at.x, s.at.z)), s.yaw, world);
                        self.liveries[i] = [1.0; 4];
                    }
                    return;
                }
                // not on top of someone who has stopped there meanwhile
                if self.cars.iter().all(|o| o.pos.distance(s.at) > if car < CARS.len() || o.ride().is_none() { if car < CARS.len() { 6.0 } else { 3.5 } } else { 1.2 }) {
                    let k = self.push(Vehicle::from_parts(p, s.at, s.yaw, world), [1.0; 4]);
                    if let (Some(d), Some(c)) = (s.driver, &mut self.coming) {
                        c.driven.push((d, k));
                    }
                }
            }
            Err(TryRecvError::Empty) => {
                if c.spots.is_empty() && c.driven.is_empty() {
                    self.coming = None;
                }
            }
            Err(TryRecvError::Disconnected) => self.coming = None,
        }
    }
}

/// How a finish is drawn.
struct Paint {
    color: [f32; 4],
    metal: f32,
    rough: f32,
    mat: u32,
    /// Light that reaches it: what sits under the skin of the car lies in the dark.
    open: f32,
}

impl Paint {
    fn vertex(&self, at: Vec3, normal: Vec3) -> Vertex {
        Vertex { pos: at.to_array(), normal: normal.to_array(), uv: [0.0; 2], color: self.color, mat: self.mat, aux: self.metal, wind: self.rough, ao: self.open }
    }
}

fn paint(f: Finish, trim: &Trim) -> Paint {
    let m = |c: [f32; 3], metal: f32, rough: f32, open: f32| Paint { color: [c[0], c[1], c[2], 1.0], metal, rough, mat: mat::METAL, open };
    let lacquer = |c: [f32; 3], metal: f32| Paint { mat: mat::GLOSS_PAINT, ..m(c, metal, 0.42, 1.0) };
    let clear = |c: [f32; 3], a: f32| Paint { color: [c[0], c[1], c[2], a], mat: mat::GLASS_CLEAR, ..m(c, 0.0, 0.06, 1.0) };
    match f {
        Finish::Paint => lacquer(trim.paint, trim.metal * 0.6),
        Finish::Second => lacquer(trim.second, 0.0),
        Finish::Third => lacquer(trim.carpet, 0.0),
        Finish::Moulded => m(trim.second, 0.0, 0.68, 1.0),
        Finish::Cladding => m([0.072, 0.071, 0.075], 0.0, 0.68, 1.0),
        Finish::Under => m([0.03; 3], 0.0, 0.7, 0.4),
        Finish::Chrome | Finish::Mirror => m([0.80, 0.81, 0.83], 1.0, 0.08, 1.0),
        Finish::Steel | Finish::Tube => m([0.40, 0.40, 0.41], 1.0, 0.45, 0.45),
        Finish::Iron => m([0.10; 3], 0.5, 0.65, 0.4),
        Finish::Silver => m([0.46, 0.46, 0.47], 0.55, 0.45, 0.9),
        Finish::Brushed => m([0.50, 0.495, 0.48], 0.95, 0.40, 1.0),
        Finish::Copper => m([0.72, 0.38, 0.23], 1.0, 0.24, 0.9),
        Finish::Alloy => m([0.70, 0.70, 0.71], 1.0, 0.32, 0.6),
        Finish::Glass | Finish::Pane => clear([0.02, 0.03, 0.028], 0.22),
        Finish::Smoked => clear([0.012, 0.014, 0.014], 0.72),
        Finish::LampGlass => clear([0.5, 0.52, 0.53], 0.10),
        Finish::Fluted => clear([0.5, 0.52, 0.53], 0.22),
        Finish::RedLens => clear([0.42, 0.008, 0.006], 0.80),
        Finish::AmberLens => clear([0.60, 0.17, 0.01], 0.75),
        Finish::BlueLens => clear([0.03, 0.10, 0.62], 0.75),
        Finish::Tape => Paint { mat: mat::GLOSS_PAINT, ..m([0.23, 0.008, 0.015], 0.0, 0.3, 1.0) },
        Finish::Red => Paint { mat: mat::GLOSS_PAINT, ..m([0.42, 0.01, 0.01], 0.0, 0.2, 1.0) },
        Finish::Amber => Paint { mat: mat::GLOSS_PAINT, ..m([0.60, 0.17, 0.01], 0.0, 0.2, 1.0) },
        Finish::Tyre => m([0.026, 0.025, 0.024], 0.0, 0.92, 0.9),
        Finish::White => m([0.58, 0.57, 0.54], 0.0, 0.75, 1.0),
        Finish::Rubber | Finish::Black => m([0.016; 3], 0.0, 0.65, 0.8),
        Finish::Leather => m(trim.seats, 0.0, 0.55, 0.5),
        Finish::Carpet => m(trim.carpet, 0.0, 1.0, 0.35),
        Finish::Walnut => Paint { mat: mat::GLOSS_PAINT, ..m([0.085, 0.038, 0.017], 0.0, 0.4, 0.5) },
        Finish::Wood => Paint { mat: mat::GLOSS_PAINT, ..m([0.24, 0.10, 0.03], 0.0, 0.4, 0.6) },
        Finish::Cloth => m([0.03, 0.03, 0.032], 0.0, 0.95, 0.5),
        Finish::Lining => m([0.40, 0.38, 0.34], 0.0, 0.95, 0.4),
        Finish::Dial => m([0.02; 3], 0.0, 0.3, 0.5),
        Finish::Carbon => lacquer([0.022, 0.022, 0.024], 0.2),
        Finish::Gold => m([0.80, 0.52, 0.17], 1.0, 0.22, 1.0),
        Finish::Weave => m(trim.seats, 0.0, 0.95, 0.3),
        Finish::Fascia => m(trim.seats, 0.0, 0.55, 0.6),
        Finish::FasciaDark => m(trim.carpet.map(|c| c * 0.55), 0.0, 0.55, 0.6),
        Finish::Titanium => m([0.46, 0.40, 0.34], 1.0, 0.30, 0.8),
        Finish::GlowBlue => Paint { mat: mat::EMISSIVE, ..m([0.45, 1.3, 3.0], 0.0, 0.3, 1.0) },
        Finish::GlowAmber => Paint { mat: mat::EMISSIVE, ..m([2.6, 0.9, 0.08], 0.0, 0.3, 1.0) },
        Finish::GlowRed => Paint { mat: mat::EMISSIVE, ..m([2.5, 0.08, 0.05], 0.0, 0.3, 1.0) },
        Finish::GlowGreen => Paint { mat: mat::EMISSIVE, ..m([0.2, 2.0, 0.45], 0.0, 0.3, 1.0) },
    }
}

fn see_through(f: Finish) -> bool {
    matches!(f, Finish::Glass | Finish::Pane | Finish::Smoked | Finish::LampGlass | Finish::Fluted | Finish::RedLens | Finish::AmberLens | Finish::BlueLens)
}

/// What can be drawn in one go: everything solid, and everything one can see through.
#[derive(Clone, Default)]
struct Pair {
    solid: Option<Arc<Mesh>>,
    clear: Option<Arc<Mesh>>,
}

/// Points and triangles of some parts of a skin.
type Share = (u32, std::ops::Range<u32>, std::ops::Range<u32>);

impl Pair {
    /// `only` picks triangles by where a corner of them is across the car, left positive.
    #[allow(clippy::too_many_arguments)]
    fn new(pat: &Pattern, shares: impl Iterator<Item = Share>, only: Option<bool>, points: &[Vec3], normals: &[Vec3], tris: &[[u32; 3]], off: Vec3) -> Self {
        let mut m = [Mesh::default(), Mesh::default()];
        for (part, p, t) in shares {
            let f = pat.parts[part as usize].finish;
            let look = paint(f, &pat.trim);
            let m = &mut m[usize::from(see_through(f))];
            let to = m.vertices.len() as u32;
            let r = p.start as usize..p.end as usize;
            m.vertices.extend(points[r.clone()].iter().zip(&normals[r]).map(|(x, n)| look.vertex(*x - off, *n)));
            let mine = |t: &&[u32; 3]| only.is_none_or(|left| (pat.skin.points[t[0] as usize].x > 0.0) == left);
            m.indices.extend(tris[t.start as usize..t.end as usize].iter().filter(mine).flatten().map(|i| i - p.start + to));
        }
        let [solid, clear] = m.map(|m| (!m.indices.is_empty()).then(|| Arc::new(m)));
        Self { solid, clear }
    }

    /// The same of parts that have been made lighter.
    fn light(pat: &Pattern, parts: &[Far], off: Vec3) -> Self {
        let mut m = [Mesh::default(), Mesh::default()];
        for f in parts {
            let finish = pat.parts[f.id as usize].finish;
            let look = paint(finish, &pat.trim);
            let m = &mut m[usize::from(see_through(finish))];
            let to = m.vertices.len() as u32;
            m.vertices.extend(f.points.iter().zip(&f.normals).map(|(x, n)| look.vertex(*x - off, *n)));
            m.indices.extend(f.tris.iter().flatten().map(|i| i + to));
        }
        let [solid, clear] = m.map(|m| (!m.indices.is_empty()).then(|| Arc::new(m)));
        Self { solid, clear }
    }

    fn draw(&self, model: Mat4, out: &mut Vec<TexturedDraw>) {
        for (mesh, blend) in [(&self.solid, false), (&self.clear, true)] {
            if let Some(mesh) = mesh {
                out.push(TexturedDraw { skin: None, mesh: mesh.clone(), model, albedo: PLAIN.clone(), normal: None, metal_rough: None, blend, wet: 0.0 });
            }
        }
    }
}

/// The colours are in the vertices.
static PLAIN: LazyLock<Texture> = LazyLock::new(|| Arc::new(image::RgbaImage::from_pixel(1, 1, image::Rgba([255; 4]))));

/// The meshes of one car, made anew only when its shape has changed.
#[derive(Default)]
pub struct PartsSkin {
    revision: Option<u32>,
    /// The body; that of a two-wheeler in as many shares as move by themselves.
    body: Vec<(Goes, Pair)>,
    /// With their tyres, and without.
    wheels: [[Pair; 2]; 4],
    /// What turns with the steering, and the middle of it.
    helm: Pair,
    boss: Vec3,
    pushed: Vec3,
    webs: Vec<Web>,
    cracks: Option<Arc<Mesh>>,
    bags: Vec<Bag>,
    /// The cloth as it lies in the end.
    empty: Vec<Arc<Mesh>>,
    /// Panels that hang and swing, in the order of [`Shell::dangling`].
    dangling: Vec<Pair>,
    scraps: Vec<(Arc<Scrap>, Pair)>,
    under: Option<Arc<Mesh>>,
    light: Kept,
    /// Which of the lighter ones is drawn, 0 for the whole car.
    step: usize,
}

/// The parts that turn with the steering, the rim first.
fn helm(pat: &Pattern) -> Option<Vec<usize>> {
    let rim = pat.parts.iter().position(|p| p.name == "steering wheel rim" || p.name == "steering wheel")?;
    let r = |k: usize| &pat.skin.points[pat.parts[k].points.start as usize..pat.parts[k].points.end as usize];
    let (lo, hi) = r(rim).iter().fold((Vec3::MAX, Vec3::MIN), |(lo, hi), p| (lo.min(*p), hi.max(*p)));
    // what belongs to it and lies within it
    let within = |k: &usize| r(*k).iter().all(|p| p.cmpge(lo - 0.05).all() && p.cmple(hi + 0.05).all());
    let mine = (0..pat.parts.len()).filter(|k| *k != rim && pat.parts[*k].body == pat.parts[rim].body && seat::turns(&pat.parts[*k].name)).filter(within);
    Some(std::iter::once(rim).chain(mine).collect())
}

/// The dark under a car: a soft patch in the frame of its footprint, one metre to a side.
fn shade() -> Mesh {
    const N: usize = 12;
    let mut m = Mesh::default();
    for i in 0..=N {
        for k in 0..=N {
            let at = |j: usize| 2.0 * j as f32 / N as f32 - 1.0;
            let (x, z) = (at(k), at(i));
            // full in the middle, gone at the rim
            let edge = |a: f32| 1.0 - ((a.abs() - 0.55) / 0.45).clamp(0.0, 1.0);
            let dark = edge(x) * edge(z);
            m.vertices.push(Vertex { pos: [x, 0.0, z], normal: [0.0, 1.0, 0.0], uv: [0.0; 2], color: [0.0, 0.0, 0.0, 0.85 * dark * dark * (3.0 - 2.0 * dark)], mat: mat::METAL, aux: 0.0, wind: 1.0, ao: 0.0 });
            if i < N && k < N {
                let a = (i * (N + 1) + k) as u32;
                let b = a + N as u32 + 1;
                m.indices.extend([a, b, a + 1, a + 1, b, b + 1]);
            }
        }
    }
    m
}

impl PartsSkin {
    /// How far the steering wheel is from where it was built (frame of the car).
    #[must_use]
    pub fn wheel_pushed(&self) -> Vec3 {
        self.pushed
    }

    /// How many ticks of folding the mesh is behind; none if it cannot wait.
    #[must_use]
    pub fn behind(&self, shell: &Shell) -> Option<u32> {
        self.revision.filter(|_| shell.crashing()).map(|r| shell.revision().wrapping_sub(r)).filter(|n| *n < 12)
    }

    /// Add what is to be drawn of `car`. While its metal folds, bending the mesh may wait for a
    /// frame or two (`waits`): it still flies on with the car. From `far` off (m, see [`looks`]) it
    /// is drawn lighter, `new` holding what there is for cars as they left the factory.
    pub fn draws(&mut self, car: &Vehicle, shell: &Shell, waits: bool, far: f32, new: &Shelf, out: &mut Vec<TexturedDraw>) {
        let pat = shell.pattern();
        let (pos, rot) = (car.pos, car.rot);
        // folding metal, panels that swing and cloth in the wind need the whole car
        let calm = !shell.crashing() && shell.dangling().is_empty() && car.airbags().is_none();
        let distant = far > afar::DENTS;
        let step = if calm || distant { afar::step(self.step, far) } else { 0 };
        let light = if step == 0 {
            None
        } else {
            let there = || (0..pat.parts.len()).map(|k| shell.wreck().drawn(k)).collect();
            self.light.get(pat, shell.revision(), car.ride().is_some(), || new.get(pat), || (shell.skin(pos, rot).0, there())).or_else(|| self.light.last().filter(|_| distant))
        };
        self.step = if light.is_some() { step } else { 0 };
        let light = light.as_deref().map(|l| l.step(step));
        let share = |k: usize| (k as u32, pat.parts[k].points.clone(), pat.parts[k].tris.clone());
        if self.revision.is_none() && light.is_none() {
            let s: &Skin = &pat.skin;
            self.wheels = std::array::from_fn(|w| {
                [false, true].map(|bare| {
                    let on = (0..pat.parts.len()).filter(|&k| pat.parts[k].wheel == Some(w as u8) && !(bare && rubber(pat, k)));
                    Pair::new(pat, on.map(share), None, &s.points, &s.normals, &s.tris, pat.hubs[w])
                })
            });
        }
        // while metal folds the mesh is in the frame of this very moment
        if self.revision != Some(shell.revision()) && !waits && light.is_none() {
            self.revision = Some(shell.revision());
            let (points, normals) = shell.skin(pos, rot);
            let hangs = |k: &usize| shell.dangling().iter().any(|d| d.bodies.contains(&pat.parts[*k].body));
            let wheel = helm(pat).filter(|_| car.cockpit().is_some() && car.ride().is_none());
            let turns = |k: &usize| wheel.as_ref().is_some_and(|w| w.contains(k));
            let own = |k: &usize| pat.parts[*k].wheel.is_none() && shell.wreck().drawn(*k) && !hangs(k) && !turns(k);
            if let Some(w) = &wheel {
                let r = &pat.parts[w[0]].points;
                let rim = &points[r.start as usize..r.end as usize];
                self.boss = rim.iter().sum::<Vec3>() / rim.len() as f32;
                let new = &pat.skin.points[r.start as usize..r.end as usize];
                self.pushed = self.boss - (new.iter().sum::<Vec3>() / new.len() as f32 - shell.origin());
                self.helm = Pair::new(pat, w.iter().copied().filter(|k| shell.wreck().drawn(*k) && !hangs(k)).map(share), None, &points, &normals, &pat.skin.tris, self.boss);
            }
            let seen = shell.wreck().cracks();
            // a web that grows a little is not drawn anew
            if seen.len() != self.webs.len() || seen.iter().zip(&self.webs).any(|(c, w)| c.size > 1.2 * w.of.size || c.at != w.of.at) {
                self.webs = seen.iter().filter_map(|c| Web::new(pat, *c)).collect();
            }
            let there = (0..pat.parts.len()).any(|k| live::crack::laminated(&pat.parts[k].name) && own(&k));
            self.cracks = (there && !self.webs.is_empty()).then(|| Arc::new(cracks::mesh(&self.webs, pat, &points)));
            self.bags = car.cockpit().map_or_else(Vec::new, |c| airbag::bags(pat, &points, c.column()));
            self.empty.clear();
            self.dangling = shell.dangling().iter().map(|d| Pair::new(pat, d.parts.iter().map(|k| *k as usize).filter(|k| shell.wreck().drawn(*k)).map(share), None, &points, &normals, &pat.skin.tris, Vec3::ZERO)).collect();
            let some = |goes: Goes| {
                let left = goes.pedal();
                let x = if left == Some(true) { 1.0 } else { -1.0 };
                let mine = (0..pat.parts.len()).filter(own).filter(|k| car.ride().is_none() || Goes::of(&pat.parts[*k].name, x) == goes);
                (goes, Pair::new(pat, mine.map(share), left, &points, &normals, &pat.skin.tris, Vec3::ZERO))
            };
            self.body = if car.ride().is_some() { Goes::ALL.map(some).to_vec() } else { vec![some(Goes::Frame)] };
        }
        let frame = Mat4::from_rotation_translation(rot, pos);
        for (w, pairs) in light.map_or(&self.wheels, |l| &l.wheels).iter().enumerate() {
            let pair = &pairs[usize::from(car.corners[w].bare())];
            if !(0..pat.parts.len()).any(|k| pat.parts[k].wheel == Some(w as u8) && shell.wreck().drawn(k)) {
                continue;
            }
            let wheel = &car.wheels[w];
            if car.ride().is_some_and(|r| !r.down()) && !shell.crashing() {
                // round its own axle, then about the steering head, which leans back
                let goes = if w < 2 { Goes::FrontSpin } else { Goes::RearSpin };
                pair.draw(frame * car.part_place(goes) * Mat4::from_translation(wheel.hub_rest), out);
                continue;
            }
            let hub = rot.inverse() * (wheel.hub - pos);
            let bent = shell.wheel(w, pos, rot).1;
            pair.draw(frame * Mat4::from_rotation_translation(bent * Quat::from_rotation_y(-wheel.steer) * Quat::from_rotation_z(car.corners[w].camber) * Quat::from_rotation_x(wheel.spin), hub), out);
        }
        // no sky gets under a car that stands on its wheels
        if car.wheels.iter().all(|w| w.contact) {
            let at = car.wheels.each_ref().map(|w| w.contact_point);
            let (ahead, left) = (at[0] + at[1] - at[2] - at[3], at[0] + at[2] - at[1] - at[3]);
            let up = ahead.cross(left).normalize_or(Vec3::Y);
            let (lo, hi) = shell.hull();
            let ahead = ahead.normalize_or(Vec3::Z);
            let q = Quat::from_mat3(&bevy_math::Mat3::from_cols(up.cross(ahead), up, ahead));
            let size = Vec3::new(0.5 * (hi.x - lo.x) * 1.12, 1.0, 0.5 * (hi.z - lo.z) * 1.08);
            let mid = at.iter().sum::<Vec3>() * 0.25 + up * 0.02;
            let mesh = self.under.get_or_insert_with(|| Arc::new(shade())).clone();
            out.push(TexturedDraw { skin: None, mesh, model: Mat4::from_scale_rotation_translation(size, q, mid), albedo: PLAIN.clone(), normal: None, metal_rough: None, blend: true, wet: 0.0 });
        }
        self.scraps.retain(|(s, _)| shell.scraps.iter().any(|x| Arc::ptr_eq(&x.scrap, s)));
        for x in &shell.scraps {
            if !self.scraps.iter().any(|(s, _)| Arc::ptr_eq(s, &x.scrap)) {
                let m = &x.scrap.mesh;
                self.scraps.push((x.scrap.clone(), Pair::new(pat, x.scrap.parts.iter().cloned(), None, &m.points, &m.normals, &m.tris, Vec3::ZERO)));
            }
            if let Some((_, pair)) = self.scraps.iter().find(|(s, _)| Arc::ptr_eq(s, &x.scrap)) {
                pair.draw(Mat4::from_rotation_translation(x.body.rot, x.body.pos), out);
            }
        }
        // the lighter ones have such a panel where it was
        for (d, pair) in shell.dangling().iter().zip(&self.dangling).filter(|_| light.is_none()) {
            let ((q, m), o) = (d.place(), shell.origin());
            // it turns in the frame of the drawing, the mesh is in that of the car
            pair.draw(frame * Mat4::from_rotation_translation(q, q * o + m - o), out);
        }
        if let (Some(c), None) = (car.cockpit(), light) {
            let turn = Quat::from_axis_angle(c.column(), car.helm());
            self.helm.draw(frame * Mat4::from_rotation_translation(turn, self.boss), out);
        }
        if let (Some(mesh), None) = (&self.cracks, light) {
            out.push(TexturedDraw { skin: None, mesh: mesh.clone(), model: frame, albedo: PLAIN.clone(), normal: None, metal_rough: None, blend: true, wet: 0.0 });
        }
        if let Some(t) = car.airbags() {
            let cloth = |mesh: Arc<Mesh>| TexturedDraw { skin: None, mesh, model: frame, albedo: PLAIN.clone(), normal: None, metal_rough: None, blend: false, wet: 0.0 };
            if t < airbag::LIES {
                let head = car.cockpit().filter(|_| car.occupied).map(|c| c.eye() + rot.inverse() * car.lurch());
                // the first bag is the driver's
                out.extend(self.bags.iter().enumerate().map(|(k, b)| cloth(Arc::new(b.mesh(t, head.filter(|_| k == 0))))));
            } else {
                if self.empty.is_empty() {
                    self.empty = self.bags.iter().map(|b| Arc::new(b.mesh(airbag::LIES, None))).collect();
                }
                out.extend(self.empty.iter().cloned().map(cloth));
            }
        }
        for (goes, pair) in light.map_or(&self.body, |l| &l.body) {
            pair.draw(frame * car.part_place(*goes), out);
        }
    }
}

/// A car made of parts, by name.
#[cfg(test)]
pub fn shell_named(name: &str) -> Arc<Pattern> {
    Arc::new(ready((0..CARS.len()).find(|k| made(*k).name == name).expect("built")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_blow_on_the_windscreen_draws_a_web_within_the_glass() {
        let p = shell_named("poplin");
        let r = &p.parts.iter().find(|x| x.name == "windscreen").expect("glass").points;
        let glass = &p.skin.points[r.start as usize..r.end as usize];
        let at = glass.iter().sum::<Vec3>() / glass.len() as f32;
        let from = std::time::Instant::now();
        let web = Web::new(&p, live::crack::Crack { at, size: 0.5 }).expect("a web");
        let m = cracks::mesh(&[web], &p, &p.skin.points);
        println!("{} lines in {:?}", m.vertices.len() / 4, from.elapsed());
        assert!((150..3000).contains(&(m.vertices.len() / 4)));
        let far = m.vertices.iter().map(|v| Vec3::from(v.pos)).map(|v| glass.iter().map(|g| g.distance(v)).fold(f32::MAX, f32::min)).fold(0.0, f32::max);
        assert!(far < 0.08, "{far} m off the glass");
    }

    #[test]
    fn the_steering_wheel_is_told_from_its_column() {
        for name in ["poplin", "denim", "twill"] {
            let p = shell_named(name);
            let turning: Vec<&str> = helm(&p).expect("a wheel").iter().map(|k| p.parts[*k].name.as_str()).collect();
            println!("{name}: {turning:?}");
            assert!(turning.len() > 1 && turning.len() < 14);
            assert!(!turning.iter().any(|n| n.contains("column")));
        }
    }

    #[test]
    fn every_car_finds_a_place_apart_from_the_others_round_the_island() {
        let lay = crate::play::world::test_layout();
        let world = crate::play::world::IslandWorld::new(lay);
        let which: Vec<usize> = (0..CARS.len()).collect();
        let s = spots(lay, &world, &[], &which);
        assert_eq!(s.iter().map(|s| s.car).collect::<Vec<_>>(), which);
        for (i, a) in s.iter().enumerate() {
            assert!(s[..i].iter().all(|b| a.at.distance(b.at) > 9.0), "{i} stands too near another");
        }
        let parked: Vec<Vec3> = s.iter().map(|x| x.at).collect();
        let bikes: Vec<usize> = (CARS.len()..CARS.len() + CYCLES.len()).collect();
        let r = racks(lay, &world, &parked, &bikes);
        assert_eq!(r.len(), bikes.len(), "every two-wheeler has a place");
        for (i, a) in r.iter().enumerate() {
            assert!(r[..i].iter().all(|b| a.at.distance(b.at) > 1.4) && parked.iter().all(|p| a.at.distance(*p) > 4.0), "{} stands too near another", made(a.car).name);
            assert!(a.at.distance(lay.harbor.plaza) < 400.0 || !lay.trails.is_empty(), "{} is {} m from the harbour", made(a.car).name, a.at.distance(lay.harbor.plaza));
        }
        let near = s.iter().filter(|x| x.at.distance(s[0].at) < FETCH).count();
        assert!((FIRST..30).contains(&near), "{near} cars would load at the harbour");
    }

    #[test]
    fn a_car_turning_across_traffic_is_thrown_up() {
        let lay = crate::play::world::test_layout();
        let world = crate::play::world::IslandWorld::new(lay);
        let shells = ["poplin", "denim"].map(|n| Arc::new(ready((0..CARS.len()).find(|k| made(*k).name == n).expect("built"))));
        let mut best = 0.0f32;
        // a crash hangs on millimetres of road, so a few speeds more when these stay low
        let speeds = [([0, 0], 70.0), ([0, 0], 100.0), ([1, 0], 85.0), ([0, 0], 94.0), ([0, 0], 106.0), ([1, 0], 98.0), ([0, 0], 88.0)];
        for (k, (names, kmh)) in speeds.into_iter().enumerate() {
            if k > 2 && best > 0.6 {
                break;
            }
            let mut g = Garage::new();
            for k in names {
                g.push(Vehicle::from_parts(shells[k].clone(), Vec3::new(0.0, 50.0, 20.0 * g.cars.len() as f32), 0.0, &world), [1.0; 4]);
            }
            g.clash_course(lay, &world, kmh).expect("a straight road");
            let from = [0, 1].map(|i| g.cars[i].pos.y);
            let mut seen = [(0.0f32, 0.0f32); 2];
            for _ in 0..480 {
                g.step_120hz(None, &world);
                for i in 0..2 {
                    let c = &g.cars[i];
                    seen[i] = (seen[i].0.max(c.pos.y - from[i]), seen[i].1.max(c.up().y.clamp(-1.0, 1.0).acos().to_degrees()));
                }
            }
            println!("{names:?} {kmh} {seen:.2?}, airbags {:?}", g.cars[0].airbags());
            // only the saloon has any
            assert_eq!(g.cars[0].airbags().is_some(), names[0] == 0);
            best = best.max(seen[0].0).max(seen[1].0);
        }
        assert!(best > 0.6, "{best} m");
    }

    /// One crash says little, the next km/h may throw a car twice as high: twelve of them do.
    #[test]
    fn cars_that_meet_jump_high_on_average_and_no_hood_stays_in_a_cabin() {
        use rayon::prelude::*;
        let lay = crate::play::world::test_layout();
        let shell = shell_named("poplin");
        // The island first: built inside the loop, its own threads would wait for the loop's.
        drop(crate::play::world::IslandWorld::new(lay));
        let r: Vec<(f32, f32, f32, f32)> = (0..12).into_par_iter().with_max_len(1).map(|k| {
            let kmh = 62.0 + 4.0 * k as f32;
            let world = crate::play::world::IslandWorld::new(lay);
            let mut g = Garage::new();
            for z in [0.0, 20.0] {
                g.push(Vehicle::from_parts(shell.clone(), Vec3::new(0.0, 50.0, z), 0.0, &world), [1.0; 4]);
            }
            g.clash_course(lay, &world, kmh).expect("road");
            let from = [0, 1].map(|i| g.cars[i].pos.y);
            let (mut high, mut tilt) = (0.0f32, 0.0f32);
            for _ in 0..240 {
                g.step_120hz(None, &world);
                for i in 0..2 {
                    high = high.max(g.cars[i].pos.y - from[i]);
                    tilt = tilt.max(g.cars[i].up().y.clamp(-1.0, 1.0).acos().to_degrees());
                }
            }
            let deep = g.cars[0].shell().expect("parts").wreck().hood_in_cabin();
            (kmh, high, tilt, deep)
        }).collect();
        let n = r.len() as f32;
        let (high, tilt) = (r.iter().map(|x| x.1).sum::<f32>() / n, r.iter().map(|x| x.2).sum::<f32>() / n);
        println!("{high:.2} m and {tilt:.0} degrees on average: {r:.2?}");
        for (kmh, _, _, deep) in &r {
            assert!(*deep < 0.02, "{kmh} km/h: the hood is {deep} m in the cabin");
        }
        // half a metre on flat ground and on every even stretch of the coast road (1.5 m was a road
        // with land sticking up through it)
        assert!(high > 0.3, "only {high:.2} m on average");
    }

    #[test]
    fn a_hard_hit_breaks_off_crumbs_and_holds_the_cars_for_an_instant() {
        let lay = crate::play::world::test_layout();
        let world = crate::play::world::IslandWorld::new(lay);
        let shell = Arc::new(ready((0..CARS.len()).find(|k| made(*k).name == "poplin").expect("built")));
        let mut g = Garage::new();
        for z in [0.0, 20.0] {
            g.push(Vehicle::from_parts(shell.clone(), Vec3::new(0.0, 50.0, z), 0.0, &world), [1.0; 4]);
        }
        g.clash_course(lay, &world, 100.0).expect("a straight road");
        while g.shards.is_empty() {
            assert!((0..2).all(|i| g.cars[i].vel.is_finite() && g.cars[0].vel.length() > 20.0), "they never met");
            g.step_120hz(None, &world);
        }
        assert!(g.shards.len() >= 40, "{}", g.shards.len());
        g.hold(0.05);
        let from = g.cars[0].pos;
        (0..6).for_each(|_| g.step_120hz(None, &world));
        let held = g.cars[0].pos.distance(from);
        let from = g.cars[0].pos;
        (0..6).for_each(|_| g.step_120hz(None, &world));
        assert!(held < 0.6 * g.cars[0].pos.distance(from), "{held}");
    }
}
