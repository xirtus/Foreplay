// SPDX-License-Identifier: MPL-2.0
//! The same cars, light enough to wreck while somebody drives them.
//!
//! The crash solver takes minutes for a tenth of a second. Here every part keeps its place, its
//! weight, its welds and its bolts, but a pressing is carried by a handful of nodes instead of
//! thousands of triangles. Struts between the nodes push back no harder than the folding metal
//! would, and stay short once they have been pushed: that is what eats the speed of the car.
//! Castings move as solid bodies, joints let go at their strength, and what is no longer held by
//! anything flies off. Struts are solved by position with a capped force, so a step of half a
//! millisecond is stable whatever the car hits.
//!
//! A [`Pattern`] is worked out once for each kind of car and shared; a [`Wreck`] is one car's own
//! damage, and costs nothing until something hits it.

use crate::coarse::{Sheets, coarsen_for_show};
use crate::kit::{Car, Finish, Trim};
use crate::rig::{Item, Rig, Role};
use crate::vehicle::MatterKind;
use bevy_math::{Mat3, Quat, Vec3};
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::OnceLock;

mod balance;
mod cowl;
pub mod crack;
pub mod dangle;
pub mod dent;
mod doors;
mod keep;
pub use balance::{Balance, Corner, Load, Pivot};
pub use doors::Door;
pub use keep::key;

/// Speed at which things that have got into each other are eased apart, m/s.
pub const EASE: f32 = 1.0;
/// Seconds in one step of the solver.
pub const STEP: f32 = 5.0e-4;
/// Share of the squash load at which folding metal really gives, over what thin-wall theory says.
const FOLDING: f32 = 0.6;
/// Share of the strain past 0.4 of its limit that a strut forgets every step.
const CREEP: f32 = 0.5;
/// Newtons between two nodes that have run into each other.
const JAMMED: f32 = 2.0e4;
/// Metres a joint stretches before it lets go.
const GIVE: f32 = 0.03;
/// Folds of crumpled sheet are about this long.
const FOLD: f32 = 0.16;

/// Builds a bounded dedicated Rayon thread pool (clamped to `1..=8`, including
/// a dedicated 1-thread pool so `par_iter()` never leaks onto Rayon's global pool).
/// Returns `None` only if OS thread creation fails.
fn build_dedicated_pool(threads: usize, prefix: &'static str) -> Option<rayon::ThreadPool> {
    let n = threads.clamp(1, 8);
    rayon::ThreadPoolBuilder::new()
        .num_threads(n)
        .thread_name(move |idx| format!("{prefix}-{idx}"))
        .build()
        .ok()
}

fn parse_pool_threads(var_name: &str, default_threads: usize) -> usize {
    std::env::var(var_name)
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(default_threads)
        .clamp(1, 8)
}

/// Bounded Rayon pool dedicated to live crash stepping, skinning, and settling.
/// Returns `None` only if constructing the dedicated pool fails.
fn live_pool() -> Option<&'static rayon::ThreadPool> {
    static POOL: OnceLock<Option<rayon::ThreadPool>> = OnceLock::new();
    POOL.get_or_init(|| {
        let default_threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(4));
        let threads = parse_pool_threads("FP_CRUMPLE_LIVE_THREADS", default_threads);
        build_dedicated_pool(threads, "crumple-live")
    })
    .as_ref()
}

fn run_in_live<R: Send>(pool: Option<&rayon::ThreadPool>, f: impl FnOnce() -> R + Send) -> R {
    match pool {
        Some(pool) if pool.current_thread_index().is_some() => f(),
        Some(pool) => pool.install(f),
        None => f(),
    }
}

/// Run `f` inside the dedicated live crumple pool, executing inline when already on it
/// (zero re-install overhead for nested `skin`/`settle` -> `field`). Falls back inline
/// only if pool creation failed.
fn in_live_pool<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    run_in_live(live_pool(), f)
}

/// Test-only hook for isolated integration verification of [`live_pool`] saturation behavior.
#[doc(hidden)]
pub fn has_live_pool_for_test() -> bool {
    live_pool().is_some()
}

/// Test-only hook for isolated integration verification of [`in_live_pool`].
#[doc(hidden)]
pub fn run_in_live_pool_for_test<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    in_live_pool(f)
}

/// Bounded Rayon pool for background `Pattern::new` cooking when the caller has not
/// already installed its own Rayon thread pool. Returns `None` only if pool creation fails.
fn cook_pool() -> Option<&'static rayon::ThreadPool> {
    static POOL: OnceLock<Option<rayon::ThreadPool>> = OnceLock::new();
    POOL.get_or_init(|| {
        let default_threads =
            std::thread::available_parallelism().map_or(1, |n| (n.get() / 4).clamp(1, 2));
        let threads = parse_pool_threads("FP_CRUMPLE_COOK_THREADS", default_threads);
        build_dedicated_pool(threads, "crumple-cook")
    })
    .as_ref()
}

fn run_in_cook<R: Send>(pool: Option<&rayon::ThreadPool>, f: impl FnOnce() -> R + Send) -> R {
    if rayon::current_thread_index().is_some() {
        return f();
    }
    match pool {
        Some(pool) => pool.install(f),
        None => f(),
    }
}

/// Run `f` on the caller's already-installed Rayon pool if any; otherwise install into
/// the dedicated bounded cook pool. Falls back inline only if pool creation failed.
fn in_cook_pool<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    run_in_cook(cook_pool(), f)
}

/// How a body holds its shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Frame {
    /// Folds.
    Sheet,
    /// Never bends.
    Solid,
    /// Never bends, but shatters.
    Glass,
}

#[derive(Clone, Debug)]
struct Body {
    from: u32,
    to: u32,
    frame: Frame,
    mass: f32,
    /// Rolls along the road.
    rolls: bool,
    middle: Vec3,
}

/// Two nodes kept at their distance, up to a force.
#[derive(Clone, Copy, Debug)]
struct Strut {
    a: u32,
    b: u32,
    long: f32,
    /// Newtons it bears when pulled and when pushed.
    pull: f32,
    push: f32,
}

/// Keeps `mid` where it is between `a` and `b`, so that a flat panel has some stiffness.
#[derive(Clone, Copy, Debug)]
struct Bend {
    a: u32,
    b: u32,
    mid: u32,
    high: f32,
    force: f32,
}

/// Welds and bolts close together between the same two bodies.
#[derive(Clone, Copy, Debug)]
struct Joint {
    a: u32,
    b: u32,
    from: u32,
    to: u32,
}

/// A part as drawn.
#[derive(Clone, Debug)]
pub struct Part {
    pub name: String,
    pub finish: Finish,
    pub mass: f32,
    /// Which body carries it.
    pub body: u32,
    /// Its share of the points and triangles of [`Pattern::skin`].
    pub points: std::ops::Range<u32>,
    pub tris: std::ops::Range<u32>,
    /// Which wheel it turns with: front left, front right, rear left, rear right.
    pub wheel: Option<u8>,
    /// How its weight lies.
    pub load: Load,
}

/// Everything there is to draw.
#[derive(Clone, Debug, Default)]
pub struct Skin {
    pub points: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    pub tris: Vec<[u32; 3]>,
    /// Up to four nodes each point hangs from.
    hang: Vec<([u32; 4], [f32; 4])>,
}

/// One kind of car, ready to be wrecked any number of times.
#[derive(Clone, Debug)]
pub struct Pattern {
    pub name: &'static str,
    pub trim: Trim,
    pub parts: Vec<Part>,
    pub skin: Skin,
    /// Middle of each wheel: front left, front right, rear left, rear right.
    pub hubs: [Vec3; 4],
    /// Rolling radius and width of the tyres.
    pub tyre: (f32, f32),
    pub mass: f32,
    pub middle: Vec3,
    /// Corners of the box round the car.
    pub bounds: (Vec3, Vec3),
    wheel_body: [u32; 4],
    bodies: Vec<Body>,
    nodes: Vec<Vec3>,
    weight: Vec<f32>,
    body_of: Vec<u32>,
    struts: Vec<Strut>,
    bends: Vec<Bend>,
    /// Struts from here on belong to joints.
    joints: Vec<Joint>,
    /// Nodes of different bodies that must not pass through each other, and how near they may come.
    apart: Vec<(u32, u32, f32)>,
    /// For each node of a sheet the neighbours that tell how it is turned and stretched.
    ring: Vec<Vec<u32>>,
    square: Vec<Mat3>,
    out: Vec<Vec3>,
    /// The cabin floor and what surrounds it: where the car is, is where this is.
    core: Vec<u32>,
    core_body: u32,
    /// What opens.
    pub doors: Vec<Door>,
    /// The tyres: front left, front right, rear left, rear right.
    pub corners: [Corner; 4],
    /// What the suspension turns on.
    pub pivots: Vec<Pivot>,
    /// See [`Pattern::plain`]; made when it is first wanted.
    plain: std::sync::OnceLock<Vec<Vec3>>,
}

/// Spread nodes over `points`, `apart` metres from each other, at least `least` of them.
fn spread(points: &[Vec3], apart: f32, least: usize, most: usize) -> Vec<Vec3> {
    let mid = points.iter().sum::<Vec3>() / points.len().max(1) as f32;
    let Some(first) = points.iter().copied().max_by(|a, b| a.distance_squared(mid).total_cmp(&b.distance_squared(mid))) else { return vec![] };
    let mut out = vec![first];
    let mut far: Vec<f32> = points.iter().map(|p| p.distance_squared(first)).collect();
    while out.len() < most {
        let Some((k, d)) = far.iter().copied().enumerate().max_by(|a, b| a.1.total_cmp(&b.1)) else { break };
        if d < 1e-6 || (d < apart * apart && out.len() >= least) {
            break;
        }
        let p = points[k];
        out.push(p);
        for (f, q) in far.iter_mut().zip(points) {
            *f = f.min(q.distance_squared(p));
        }
    }
    out
}

/// Thickness, yield stress and width between supports of a sheet.
#[derive(Clone, Copy, Debug, Default)]
struct Metal {
    thick: f32,
    yields: f32,
    wide: f32,
    apart: f32,
}

/// Split the points of a mesh wherever it has a crease, and give each its normal.
pub(crate) fn creased(points: &[Vec3], tris: &[[u32; 3]]) -> (Vec<Vec3>, Vec<Vec3>, Vec<[u32; 3]>) {
    let flat: Vec<Vec3> = tris.iter().map(|t| {
        let c = t.map(|i| points[i as usize]);
        (c[1] - c[0]).cross(c[2] - c[0])
    }).collect();
    let mut at: Vec<Vec<u32>> = vec![vec![]; points.len()];
    for (k, t) in tris.iter().enumerate() {
        for i in t {
            at[*i as usize].push(k as u32);
        }
    }
    let (mut p, mut n, mut out) = (vec![], vec![], tris.to_vec());
    for (i, l) in at.iter().enumerate() {
        let from = p.len();
        for &k in l {
            let own = flat[k as usize].normalize_or_zero();
            let sum: Vec3 = l.iter().map(|&j| flat[j as usize]).filter(|f| f.normalize_or_zero().dot(own) > 0.80).sum();
            let sum = sum.normalize_or(own);
            let j = (from..p.len()).find(|&j| Vec3::dot(n[j], sum) > 0.995).unwrap_or_else(|| {
                p.push(points[i]);
                n.push(sum);
                p.len() - 1
            });
            for c in 0..3 {
                if tris[k as usize][c] == i as u32 {
                    out[k as usize][c] = j as u32;
                }
            }
        }
    }
    (p, n, out)
}

/// How long the edges of a part may be drawn, and how far off its true shape.
fn drawn(f: Finish, solid: bool) -> (f32, f32) {
    match f {
        Finish::Paint | Finish::Second | Finish::Third | Finish::Moulded | Finish::Cladding | Finish::Carbon => (0.032, 5e-4),
        Finish::Chrome | Finish::LampGlass | Finish::Fluted | Finish::RedLens | Finish::AmberLens | Finish::BlueLens | Finish::Red | Finish::Amber | Finish::Mirror | Finish::Dial | Finish::Gold => (0.03, 5e-4),
        Finish::Tyre | Finish::White => (0.04, 3e-3),
        Finish::Silver => (0.04, 1.0e-3),
        Finish::Glass | Finish::Pane | Finish::Smoked => (0.05, 5e-4),
        _ if solid => (0.06, 2.5e-3),
        _ => (0.05, 2.0e-3),
    }
}

/// How hard a car is to fold, against what the thickness of its sheets alone says. Muscle cars
/// and the big iron of their day take a lot and go on; small light ones give at once. Not
/// measured: these numbers set the order in which cars give up.
#[must_use]
pub fn stout(name: &str) -> f32 {
    match name.trim_end_matches("-v2") {
        "denim" | "batik" | "madras" | "paisley" => 1.9,
        "gingham" => 1.6,
        "brocade" | "chenille" | "crinoline" | "corduroy" | "melton" | "ripstop" => 1.4,
        "lame" | "tulle" | "chiffon" | "muslin" | "chambray" => 0.8,
        _ => 1.0,
    }
}

impl Pattern {
    /// Normals of the triangles round each point of the unhurt car.
    fn plain(&self) -> &[Vec3] {
        self.plain.get_or_init(|| {
            let mut old = vec![Vec3::ZERO; self.skin.points.len()];
            for t in &self.skin.tris {
                let o = t.map(|i| self.skin.points[i as usize]);
                let m = (o[1] - o[0]).cross(o[2] - o[0]);
                t.iter().for_each(|i| old[*i as usize] += m);
            }
            old.iter().map(|n| n.normalize_or_zero()).collect()
        })
    }

    /// Work out the light version of a car. Takes a second or so.
    #[must_use]
    pub fn new(car: &Car) -> Self {
        in_cook_pool(|| Self::build(car))
    }

    fn build(car: &Car) -> Self {
        let stout = stout(car.name);
        let (pieces, fixes) = (car.make)();
        let finish: Vec<Finish> = pieces.iter().map(|p| p.finish).collect();
        let loads: Vec<_> = pieces.par_iter().map(balance::load).collect();
        let items: Vec<Item> = pieces.into_iter().map(Item::from).collect();
        // the big solver's car knows where every weld lands
        let rig = Rig::new(items, &fixes, vec![], Vec3::ZERO, 0.05, 5.0e-6);
        let items = rig.items();
        let mut bodies: Vec<Body> = vec![];
        let mut metal: Vec<Metal> = vec![];
        let mut cloud: Vec<Vec<Vec3>> = vec![];
        let mut lumps: HashMap<&str, u32> = HashMap::new();
        let mut body = vec![u32::MAX; items.len()];
        for (i, p) in items.iter().enumerate() {
            let (frame, m) = match &p.role {
                Role::Sheet(m) if matches!(m.kind, MatterKind::Glass) => (Frame::Glass, Metal::default()),
                Role::Sheet(m) => (Frame::Sheet, Metal { thick: p.sheet, yields: m.flow(0.06), ..Metal::default() }),
                Role::Lump(..) => (Frame::Solid, Metal::default()),
                Role::Rides(_) => continue,
            };
            let k = match &p.role {
                Role::Lump(n, _) => *lumps.entry(n).or_insert(bodies.len() as u32),
                _ => bodies.len() as u32,
            };
            if k as usize == bodies.len() {
                bodies.push(Body { from: 0, to: 0, frame, mass: 0.0, rolls: false, middle: Vec3::ZERO });
                metal.push(m);
                cloud.push(vec![]);
            }
            body[i] = k;
            bodies[k as usize].mass += p.mass;
            let own = &rig.nets[i];
            cloud[k as usize].extend(if own.is_empty() { &p.mesh.points } else { own });
        }
        for (i, p) in items.iter().enumerate() {
            if let Role::Rides(on) = &p.role {
                let j = items.iter().position(|q| q.name == *on).expect("the rig has checked this");
                body[i] = body[j];
                bodies[body[j] as usize].mass += p.mass;
            }
        }
        // nodes
        let (mut nodes, mut weight, mut body_of) = (vec![], vec![], vec![]);
        for (k, b) in bodies.iter_mut().enumerate() {
            let c = &cloud[k];
            let (lo, hi) = c.iter().fold((Vec3::MAX, Vec3::MIN), |(l, h), p| (l.min(*p), h.max(*p)));
            let mut e = (hi - lo).to_array();
            e.sort_by(f32::total_cmp);
            if b.frame == Frame::Sheet && e[2] < 0.3 {
                b.frame = Frame::Solid; // too small to fold
            }
            let m = &mut metal[k];
            m.wide = e[1].clamp(0.05, 0.4);
            m.apart = match b.frame {
                Frame::Sheet => (0.9 * e[1]).clamp(0.10, 0.21),
                _ => (0.5 * e[2]).clamp(0.08, 0.30),
            };
            let n = spread(c, m.apart, 4, if b.frame == Frame::Sheet { 160 } else { 14 });
            b.from = nodes.len() as u32;
            weight.extend(std::iter::repeat_n(n.len() as f32 / b.mass.max(0.02), n.len()));
            body_of.extend(std::iter::repeat_n(k as u32, n.len()));
            nodes.extend(n);
            b.to = nodes.len() as u32;
            b.middle = nodes[b.from as usize..].iter().sum::<Vec3>() / (b.to - b.from) as f32;
        }
        let of = |k: u32| bodies[k as usize].from..bodies[k as usize].to;
        // struts and bends inside each sheet
        let (mut struts, mut bends) = (vec![], vec![]);
        let mut ring = vec![vec![]; nodes.len()];
        for (k, b) in bodies.iter().enumerate().filter(|b| b.1.frame == Frame::Sheet) {
            let m = metal[k];
            let from = struts.len();
            for i in b.from..b.to {
                let p = nodes[i as usize];
                let mut near: Vec<(f32, u32)> = (b.from..b.to).filter(|j| *j != i).map(|j| (p.distance(nodes[j as usize]), j)).collect();
                near.sort_by(|a, b| a.0.total_cmp(&b.0));
                // always enough to stand up by, never across a hole
                let keep = near.iter().enumerate().filter(|(n, x)| *n < 4 || (x.0 < 2.0 * m.apart && *n < 14)).map(|x| *x.1);
                for (d, j) in keep {
                    if j > i || !near_of(&nodes, b, j, i, m.apart) {
                        struts.push(Strut { a: i, b: j, long: d, pull: 0.0, push: 0.0 });
                    }
                }
                let r: Vec<u32> = near.iter().take(8).map(|x| x.1).collect();
                let mut pairs: Vec<(f32, u32, u32)> = vec![];
                for (n, &a) in r.iter().enumerate() {
                    for &c in &r[n + 1..] {
                        let (u, v) = ((nodes[a as usize] - p).normalize_or_zero(), (nodes[c as usize] - p).normalize_or_zero());
                        if u.dot(v) < -0.75 {
                            pairs.push((u.dot(v), a, c));
                        }
                    }
                }
                pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
                for &(_, a, c) in pairs.iter().take(3) {
                    let high = (0.5 * (nodes[a as usize] + nodes[c as usize])).distance(p);
                    // pressed panels are some twenty times stiffer than flat sheet
                    let force = 20.0 * m.yields * m.thick * m.thick;
                    bends.push(Bend { a, b: c, mid: i, high, force: stout * force });
                }
                ring[i as usize] = r;
            }
            let per = 2.0 * (struts.len() - from) as f32 / (b.to - b.from) as f32;
            let squash = m.yields * m.thick * m.apart / (0.25 * per);
            // mean folding load of a thin-walled box over its squash load
            let folds = (FOLDING * 3.27 * (m.thick / m.wide).powf(2.0 / 3.0)).min(1.0);
            for s in &mut struts[from..] {
                (s.pull, s.push) = (stout * squash, stout * squash * folds);
            }
        }
        // welds and bolts, gathered
        let mut spots: Vec<(u32, u32, Vec3, f32)> = vec![];
        for (&(a, b), &(p, f)) in rig.joints.iter().zip(&rig.spots) {
            let (a, b) = (body[a as usize], body[b as usize]);
            if a == b {
                continue;
            }
            match spots.iter_mut().find(|s| s.0 == a && s.1 == b && s.2.distance(p) < 0.16) {
                Some(s) => s.3 += f,
                None => spots.push((a, b, p, f)),
            }
        }
        let mut joints = vec![];
        for (a, b, p, f) in spots {
            let near = |k: u32, n: usize| {
                let mut l: Vec<(f32, u32)> = of(k).map(|i| (nodes[i as usize].distance(p), i)).collect();
                l.sort_by(|x, y| x.0.total_cmp(&y.0));
                l.truncate(n);
                l
            };
            let from = struts.len() as u32;
            let (na, nb) = (near(a, 2), near(b, 3));
            let each = stout * f * 2.0 / (na.len() * nb.len()) as f32;
            for (_, i) in &na {
                for (_, j) in &nb {
                    struts.push(Strut { a: *i, b: *j, long: nodes[*i as usize].distance(nodes[*j as usize]), pull: each, push: each.max(2.0e4) });
                }
            }
            joints.push(Joint { a, b, from, to: struts.len() as u32 });
        }
        // what may run into what
        let mut cells: HashMap<[i32; 3], Vec<u32>> = HashMap::new();
        const NEAR: f32 = 0.42;
        for (i, p) in nodes.iter().enumerate() {
            cells.entry((*p / NEAR).floor().as_ivec3().to_array()).or_default().push(i as u32);
        }
        let tied: std::collections::HashSet<(u32, u32)> = joints.iter().map(|j| (j.a.min(j.b), j.a.max(j.b))).collect();
        let mut apart: Vec<(u32, u32, f32)> = (0..nodes.len() as u32).into_par_iter().flat_map_iter(|i| {
            let p = nodes[i as usize];
            let k = (p / NEAR).floor().as_ivec3();
            let mut l: Vec<(f32, u32)> = vec![];
            for x in -1..=1 {
                for y in -1..=1 {
                    for z in -1..=1 {
                        for &j in cells.get(&[k.x + x, k.y + y, k.z + z]).into_iter().flatten() {
                            let (a, b) = (body_of[i as usize], body_of[j as usize]);
                            let d = nodes[j as usize].distance(p);
                            if a != b && d < NEAR && d > 0.03 && !(d < 0.2 && tied.contains(&(a.min(b), a.max(b)))) {
                                l.push((d, j));
                            }
                        }
                    }
                }
            }
            l.sort_by(|x, y| x.0.total_cmp(&y.0));
            // the nearest in every direction
            let mut taken: Vec<Vec3> = vec![];
            let mut out = vec![];
            for (d, j) in l {
                let u = (nodes[j as usize] - p) / d;
                if taken.iter().all(|t| t.dot(u) < 0.72) {
                    taken.push(u);
                    let solid = [i, j].into_iter().filter(|n| bodies[body_of[*n as usize] as usize].frame != Frame::Sheet).count();
                    out.push((i.min(j), i.max(j), [0.12, 0.2, 0.3][solid] * d));
                }
            }
            out
        }).collect();
        apart.sort_by_key(|x| (x.0, x.1));
        apart.dedup_by_key(|x| (x.0, x.1));
        // how sheets are turned
        let all = nodes.iter().sum::<Vec3>() / nodes.len() as f32;
        let mut out = vec![Vec3::Y; nodes.len()];
        let mut square = vec![Mat3::IDENTITY; nodes.len()];
        for i in 0..nodes.len() {
            if ring[i].is_empty() {
                continue;
            }
            let e: Vec<Vec3> = ring[i].iter().map(|j| nodes[*j as usize] - nodes[i]).collect();
            out[i] = facing(&e, nodes[i] - all);
            square[i] = squares(&e, &e, out[i], out[i]).inverse();
        }
        // where the wheels are
        let mut hubs = [Vec3::ZERO; 4];
        let mut wheel_body = [u32::MAX; 4];
        let mut tyre = (0.3, 0.2);
        for (i, p) in items.iter().enumerate().filter(|(i, p)| (finish[*i] == Finish::Tyre || p.name.ends_with(" tyre")) && !p.name.contains("spare")) {
            let (lo, hi) = p.mesh.points.iter().fold((Vec3::MAX, Vec3::MIN), |(l, h), p| (l.min(*p), h.max(*p)));
            let k = usize::from(p.name.contains("rear")) * 2 + usize::from(p.name.contains("right"));
            hubs[k] = 0.5 * (lo + hi);
            tyre = (0.5 * (hi.y - lo.y), hi.x - lo.x);
            wheel_body[k] = body[i];
            bodies[body[i] as usize].rolls = true;
        }
        // on two wheels, left and right are the same one, and the front one can be driven back
        // as far as the engine, which stops it
        if wheel_body[0] != u32::MAX && wheel_body[1] == u32::MAX {
            let behind = hubs[0].z - tyre.0 - 0.03;
            let b = &bodies[wheel_body[0] as usize];
            for i in b.from..b.to {
                for j in (0..nodes.len() as u32).filter(|j| nodes[*j as usize].z < behind && nodes[*j as usize].x.abs() < 0.25) {
                    apart.push((i.min(j), i.max(j), 0.13));
                }
            }
            apart.sort_by(|x, y| (x.0, x.1).cmp(&(y.0, y.1)).then(x.2.total_cmp(&y.2)));
            apart.dedup_by_key(|x| (x.0, x.1));
        }
        for k in [0, 2] {
            if wheel_body[k + 1] == u32::MAX {
                (hubs[k + 1], wheel_body[k + 1]) = (hubs[k], wheel_body[k]);
            }
        }
        let base = hubs[0].z - hubs[2].z;
        // floor and sills between the wheels
        let core: Vec<u32> = (0..nodes.len() as u32).filter(|i| {
            let (p, b) = (nodes[*i as usize], &bodies[body_of[*i as usize] as usize]);
            let u = (hubs[0].z - p.z) / base;
            b.frame == Frame::Sheet && !b.rolls && (0.36..0.86).contains(&u) && p.y < hubs[0].y + 0.25
        }).collect();
        let mut votes: HashMap<u32, u32> = HashMap::new();
        for i in &core {
            *votes.entry(body_of[*i as usize]).or_default() += 1;
        }
        let mut core_body = votes.into_iter().max_by_key(|v| (v.1, v.0)).map_or(0, |v| v.0);
        // a motorcycle has no cabin: it is where its engine is, whatever fairing it loses.
        // Two wheels side by side on one axle of iron are one body too, but not in one place.
        let mut core = core;
        if wheel_body[0] == wheel_body[1] && hubs[0].distance(hubs[1]) < 0.01 {
            let engine = bodies.iter().enumerate().filter(|(_, b)| b.frame == Frame::Solid && !b.rolls && b.mass > 12.0);
            if let Some((k, b)) = engine.max_by(|x, y| x.1.mass.total_cmp(&y.1.mass)) {
                (core_body, core) = (k as u32, (b.from..b.to).collect());
            }
        }
        // what is drawn
        let done: Vec<_> = items.par_iter().enumerate().with_max_len(1).map(|(i, p)| {
            let b = &bodies[body[i] as usize];
            let (size, off) = drawn(finish[i], b.frame != Frame::Sheet);
            let fine = Sheets { part: vec![0; p.mesh.tris.len()], points: p.mesh.points.clone(), tris: p.mesh.tris.clone() };
            let c = coarsen_for_show(&fine, size, off).sheets;
            let (points, normals, tris) = creased(&c.points, &c.tris);
            // small things hang from one spot, so that they stay in one piece
            let mid = p.mesh.points.iter().sum::<Vec3>() / p.mesh.points.len().max(1) as f32;
            let small = matches!(p.role, Role::Rides(_)) && p.mesh.points.iter().all(|q| q.distance(mid) < 0.12);
            let hang = points.iter().map(|q| hang(if small { mid } else { *q }, &nodes, b)).collect::<Vec<_>>();
            (points, normals, tris, hang)
        }).collect();
        let mut skin = Skin::default();
        let mut parts = vec![];
        for (i, (p, (points, normals, tris, hang))) in items.iter().zip(done).enumerate() {
            let (a, t) = (skin.points.len() as u32, skin.tris.len() as u32);
            skin.points.extend(points);
            skin.normals.extend(normals);
            skin.hang.extend(hang);
            skin.tris.extend(tris.iter().map(|t| t.map(|i| i + a)));
            parts.push(Part { name: p.name.clone(), finish: finish[i], mass: p.mass, body: body[i], points: a..skin.points.len() as u32, tris: t..skin.tris.len() as u32, wheel: turns(&p.name, body[i], &wheel_body), load: balance::held(loads[i].0, loads[i].1, &nodes, &bodies[body[i] as usize]) });
        }
        let bounds = nodes.iter().fold((Vec3::MAX, Vec3::MIN), |(l, h), p| (l.min(*p), h.max(*p)));
        let mass = bodies.iter().map(|b| b.mass).sum();
        let middle = nodes.iter().zip(&weight).map(|(p, w)| *p / *w).sum::<Vec3>() / weight.iter().map(|w| 1.0 / w).sum::<f32>();
        let (corners, pivots) = (balance::corners(items, &parts, &hubs, tyre), balance::pivots(&parts, &fixes, &hubs));
        let mut p = Self { name: car.name, trim: car.trim, parts, skin, hubs, tyre, mass, middle, bounds, wheel_body, bodies, nodes, weight, body_of, struts, bends, joints, apart, ring, square, out, core, core_body, doors: vec![], corners, pivots, plain: Default::default() };
        p.doors = doors::find(&p);
        p
    }

    /// The body of the first part with one of these names.
    #[must_use]
    pub fn body(&self, names: &[&str]) -> Option<u32> {
        names.iter().find_map(|n| self.parts.iter().find(|p| p.name == *n)).map(|p| p.body)
    }

    /// Where a body has its middle on the unharmed car.
    #[must_use]
    pub fn middle_of(&self, body: u32) -> Vec3 {
        self.bodies[body as usize].middle
    }

    /// How many nodes there are.
    #[must_use]
    pub fn nodes(&self) -> usize {
        self.nodes.len()
    }

    /// Does this node belong to a wheel?
    #[must_use]
    pub fn rolls(&self, node: usize) -> bool {
        self.bodies[self.body_of[node] as usize].rolls
    }

    /// Nodes, struts, joints and pairs that may touch.
    #[must_use]
    pub fn size(&self) -> [usize; 4] {
        [self.nodes.len(), self.struts.len(), self.joints.len(), self.apart.len()]
    }
}

/// Wheels turn; what they are bolted to does not.
fn turns(name: &str, body: u32, wheels: &[u32; 4]) -> Option<u8> {
    let k = usize::from(name.contains("rear")) * 2 + usize::from(name.contains("right"));
    // a laced wheel turns on spokes, with its hub a body of its own
    ((wheels[k] == body || name.contains("wheel hub")) && ["tyre", "wheel", "hub cap", "spinner", "disc"].iter().any(|w| name.contains(w))).then_some(k as u8)
}

/// Would `j`, going through its own neighbours, have picked `i` as well?
fn near_of(nodes: &[Vec3], b: &Body, j: u32, i: u32, apart: f32) -> bool {
    let d = nodes[j as usize].distance(nodes[i as usize]);
    let closer = (b.from..b.to).filter(|k| *k != j && nodes[*k as usize].distance(nodes[j as usize]) < d).count();
    closer < 4 || (d < 2.0 * apart && closer < 14)
}

fn hang(p: Vec3, nodes: &[Vec3], b: &Body) -> ([u32; 4], [f32; 4]) {
    let mut l: Vec<(f32, u32)> = (b.from..b.to).map(|i| (nodes[i as usize].distance(p), i)).collect();
    l.sort_by(|x, y| x.0.total_cmp(&y.0));
    // fades to nothing where the next one takes over
    let far = l.get(4).map_or(l.last().map_or(1.0, |x| x.0 * 1.5), |x| x.0).max(1e-4);
    let (mut n, mut w) = ([b.from; 4], [0.0; 4]);
    for (k, (d, i)) in l.iter().take(4).enumerate() {
        n[k] = *i;
        w[k] = (1.0 - d / far).max(0.0).powi(2) / (d + 0.02) + 1e-6;
    }
    let sum: f32 = w.iter().sum();
    (n, w.map(|x| x / sum))
}

/// The way a patch of sheet faces, on the side of `side`.
fn facing(e: &[Vec3], side: Vec3) -> Vec3 {
    let mut n = Vec3::ZERO;
    for (k, a) in e.iter().enumerate() {
        for b in &e[k + 1..] {
            let c = a.cross(*b);
            n += if c.dot(if n == Vec3::ZERO { side } else { n }) < 0.0 { -c } else { c };
        }
    }
    let n = n.normalize_or(Vec3::Y);
    if n.dot(side) < 0.0 { -n } else { n }
}

/// Sum of `now * was^T`, with the normals standing in for the missing thickness.
fn squares(now: &[Vec3], was: &[Vec3], n: Vec3, n0: Vec3) -> Mat3 {
    let outer = |a: Vec3, b: Vec3| Mat3::from_cols(a * b.x, a * b.y, a * b.z);
    let size: f32 = was.iter().map(|w| w.length_squared()).sum::<f32>() * 0.5;
    now.iter().zip(was).fold(outer(n, n0) * size, |m, (a, b)| m + outer(*a, *b))
}

/// Turn `q` towards the rotation in `a`.
fn turn(a: &Mat3, mut q: Quat, rounds: usize) -> Quat {
    for _ in 0..rounds {
        let r = Mat3::from_quat(q);
        let top = r.x_axis.cross(a.x_axis) + r.y_axis.cross(a.y_axis) + r.z_axis.cross(a.z_axis);
        let low = (r.x_axis.dot(a.x_axis) + r.y_axis.dot(a.y_axis) + r.z_axis.dot(a.z_axis)).abs() + 1e-9;
        let w = top / low;
        if w.length_squared() < 1e-14 {
            break;
        }
        q = (Quat::from_scaled_axis(w.clamp_length_max(1.0)) * q).normalize();
    }
    q
}

/// Who a car is leaning on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Whose {
    /// The ground, walls.
    #[default]
    World,
    /// Another thing that gets pushed back.
    Other,
}

/// Something solid next to a node: everything behind `at` is inside.
#[derive(Clone, Copy, Debug)]
pub struct Face {
    /// Whose it is; pushes are counted apart for each.
    pub whose: Whose,
    pub at: Vec3,
    pub normal: Vec3,
    pub velocity: Vec3,
    pub friction: f32,
}

/// One car's damage.
#[derive(Clone, Debug)]
pub struct Wreck {
    pub pattern: std::sync::Arc<Pattern>,
    /// Where every node is, in the world while it crashes.
    pub at: Vec<Vec3>,
    pub speed: Vec<Vec3>,
    /// Length of each strut now; below zero once it is gone.
    long: Vec<f32>,
    /// Length of each strut at ease; only that of a hinge ever changes.
    rest: Vec<f32>,
    ajar: doors::Ajar,
    high: Vec<f32>,
    /// How near each pair may come; less once it has been squeezed.
    near: Vec<f32>,
    turned: Vec<Quat>,
    /// Panes that have shattered.
    gone: Vec<bool>,
    /// Bodies nothing holds to the cabin any more.
    loose: Vec<bool>,
    /// Bodies still joined to each other share a number.
    group: Vec<u32>,
    was: Vec<Vec3>,
    /// Seconds spent crashing.
    pub time: f32,
    /// Length of a step (s). [`STEP`], or more for a car that nobody looks at closely.
    pub tick: f32,
    /// Joules eaten by bent metal and torn joints so far.
    pub eaten: f32,
    /// Push of the ground and walls, and of the other thing, since last asked: newton seconds, and
    /// the place times its share of the push.
    pub pushed: [(Vec3, Vec3, f32); 2],
    /// Bodies that have flown off and are somebody else's now.
    taken: Vec<bool>,
    pub broken: u32,
    cowl: Option<cowl::Cowl>,
    cracks: Vec<crack::Crack>,
    dents: Vec<dent::Dent>,
}

impl Wreck {
    /// An unharmed car, standing where it was drawn.
    #[must_use]
    pub fn new(pattern: std::sync::Arc<Pattern>) -> Self {
        let p = &pattern;
        Self {
            at: p.nodes.clone(),
            speed: vec![Vec3::ZERO; p.nodes.len()],
            long: p.struts.iter().map(|s| s.long).collect(),
            rest: p.struts.iter().map(|s| s.long).collect(),
            ajar: doors::Ajar::new(p),
            high: p.bends.iter().map(|b| b.high).collect(),
            near: p.apart.iter().map(|a| a.2).collect(),
            turned: vec![Quat::IDENTITY; p.bodies.len()],
            gone: vec![false; p.bodies.len()],
            loose: vec![false; p.bodies.len()],
            group: vec![p.core_body; p.bodies.len()],
            was: p.nodes.clone(),
            time: 0.0,
            tick: STEP,
            eaten: 0.0,
            pushed: Default::default(),
            taken: vec![false; p.bodies.len()],
            broken: 0,
            cowl: cowl::Cowl::of(p),
            cracks: vec![],
            dents: vec![],
            pattern,
        }
    }

    /// Put the car, bent as it is, at a place, moving.
    pub fn place(&mut self, to: Vec3, q: Quat, v: Vec3, spin: Vec3) {
        for i in 0..self.at.len() {
            let r = q * self.at[i];
            self.at[i] = to + r;
            self.speed[i] = v + spin.cross(r);
        }
        for t in &mut self.turned {
            *t = q * *t;
        }
    }

    /// Step once. `faces` lists for each node it names what it may touch.
    #[allow(clippy::too_many_lines)]
    pub fn step(&mut self, faces: &[(u32, Face)]) {
        let p = std::sync::Arc::clone(&self.pattern);
        let (w, dt) = (&p.weight, self.tick);
        // as much creep in a second, whatever the step
        let creep = 1.0 - (1.0 - CREEP).powf(dt / STEP);
        self.time += dt;
        self.was.copy_from_slice(&self.at);
        for ((x, v), b) in self.at.iter_mut().zip(&mut self.speed).zip(&p.body_of) {
            if !self.taken[*b as usize] {
                v.y -= 9.81 * dt;
                *x += *v * dt;
            }
        }
        let x = &mut self.at;
        let mut eaten = 0.0;
        for (s, long) in p.struts.iter().zip(&mut self.long) {
            if *long < 0.0 {
                continue;
            }
            let (a, b) = (s.a as usize, s.b as usize);
            let d = x[b] - x[a];
            let l = d.length();
            if l < 1e-6 {
                continue;
            }
            let c = l - *long;
            let ww = w[a] + w[b];
            let force = if c > 0.0 { s.pull } else { s.push };
            let most = force * dt * dt * ww;
            let mut fix = c;
            if c.abs() > most {
                fix = c.signum() * most;
                *long += c - fix;
                eaten += force * (c - fix).abs();
            }
            // metal near its limit creeps, so that little of the blow is given back
            if fix.abs() > 0.4 * most {
                let slip = creep * (fix - 0.4 * fix.signum() * most);
                *long += slip;
                eaten += force * slip.abs();
            }
            let f = d * (fix / (l * ww));
            x[a] += f * w[a];
            x[b] -= f * w[b];
        }
        for (s, high) in p.bends.iter().zip(&mut self.high) {
            let (a, b, m) = (s.a as usize, s.b as usize, s.mid as usize);
            let d = 0.5 * (x[a] + x[b]) - x[m];
            let l = d.length();
            if l < 1e-5 {
                continue;
            }
            let c = l - *high;
            let ww = w[m] + 0.25 * (w[a] + w[b]);
            let most = s.force * dt * dt * ww;
            let mut fix = c;
            if c.abs() > most {
                fix = c.signum() * most;
                *high += c - fix;
                eaten += s.force * (c - fix).abs();
            }
            if fix.abs() > 0.4 * most {
                let slip = creep * (fix - 0.4 * fix.signum() * most);
                *high += slip;
                eaten += s.force * slip.abs();
            }
            let f = d * (fix / (l * ww));
            x[m] += f * w[m];
            x[a] -= f * (0.5 * w[a]);
            x[b] -= f * (0.5 * w[b]);
        }
        self.eaten += eaten;
        for (&(a, b, _), near) in p.apart.iter().zip(&mut self.near) {
            let (a, b) = (a as usize, b as usize);
            let d = x[b] - x[a];
            let l2 = d.length_squared();
            if l2 < *near * *near && l2 > 1e-10 && !self.gone[p.body_of[a] as usize] && !self.gone[p.body_of[b] as usize] {
                let l = l2.sqrt();
                // squeezed this hard, whatever is in between gives way for good
                let ww = w[a] + w[b];
                let mut fix = l - *near;
                let most = JAMMED * dt * dt * ww;
                if -fix > most {
                    fix = -most;
                    *near = l + most;
                }
                if -fix > 0.4 * most {
                    *near -= creep * (-fix - 0.4 * most);
                }
                let f = d * (fix / (l * ww));
                x[a] += f * w[a];
                x[b] -= f * w[b];
            }
        }
        for (k, b) in p.bodies.iter().enumerate().filter(|b| b.1.frame != Frame::Sheet) {
            let r = b.from as usize..b.to as usize;
            let c = x[r.clone()].iter().sum::<Vec3>() / r.len() as f32;
            let mut m = Mat3::ZERO;
            for i in r.clone() {
                let (a, o) = (x[i] - c, p.nodes[i] - b.middle);
                m += Mat3::from_cols(a * o.x, a * o.y, a * o.z);
            }
            let q = turn(&m, self.turned[k], 2);
            self.turned[k] = q;
            let mut off = 0.0f32;
            for i in r {
                let to = c + q * (p.nodes[i] - b.middle);
                off = off.max(to.distance_squared(x[i]));
                x[i] = to;
            }
            // a pane bent by its frame
            if b.frame == Frame::Glass && !self.gone[k] && off > 0.006 * 0.006 {
                self.gone[k] = true;
            }
        }
        self.step_cowl();
        let x = &mut self.at;
        let forth = self.turned[p.core_body as usize] * Vec3::Z;
        for (i, f) in faces {
            let i = *i as usize;
            if self.taken[p.body_of[i] as usize] {
                continue;
            }
            let deep = (x[i] - f.at - f.velocity * dt).dot(f.normal);
            if deep >= 0.0 {
                continue;
            }
            // stop it, and ease it out; never fling it
            let deep = deep.max(((x[i] - self.was[i]) / dt - f.velocity).dot(f.normal) * dt - EASE * dt).min(0.0);
            let mut fix = f.normal * -deep;
            // rub, up to the push
            let s = x[i] - self.was[i] - f.velocity * dt;
            let mut s = s - f.normal * s.dot(f.normal);
            if p.bodies[p.body_of[i] as usize].rolls {
                let along = (forth - f.normal * forth.dot(f.normal)).normalize_or_zero();
                s -= along * (0.96 * s.dot(along));
            }
            let l = s.length();
            if l > 1e-9 {
                fix -= s * ((f.friction * -deep).min(l) / l);
            }
            x[i] += fix;
            let push = fix / (w[i] * dt);
            let sum = &mut self.pushed[f.whose as usize];
            *sum = (sum.0 + push, sum.1 + x[i] * push.length(), sum.2 + push.length());
        }
        for ((v, x), was) in self.speed.iter_mut().zip(&self.at).zip(&self.was) {
            *v = (*x - *was) / dt;
        }
    }

    /// Let go of joints that have stretched too far, and find what has come off.
    pub fn sort_out(&mut self) {
        let p = std::sync::Arc::clone(&self.pattern);
        let mut root: Vec<u32> = (0..p.bodies.len() as u32).collect();
        fn find(root: &mut [u32], mut i: u32) -> u32 {
            while root[i as usize] != i {
                root[i as usize] = root[root[i as usize] as usize];
                i = root[i as usize];
            }
            i
        }
        for j in &p.joints {
            let r = j.from as usize..j.to as usize;
            if self.long[r.start] < 0.0 {
                continue;
            }
            let worst = r.clone().map(|k| self.long[k] - self.rest[k]).fold(f32::MIN, f32::max);
            if worst > crack::FRAME
                && let Some(pane) = [j.a, j.b].into_iter().find(|b| p.is_laminated(*b))
            {
                let s = &p.struts[r.start];
                let node = if p.body_of[s.a as usize] == pane { s.a } else { s.b };
                self.crack(p.nodes[node as usize], 0.25 + 15.0 * (worst - crack::FRAME));
            }
            if worst > GIVE || self.gone[j.a as usize] || self.gone[j.b as usize] {
                self.long[r].fill(-1.0);
                self.broken += 1;
                continue;
            }
            let (a, b) = (find(&mut root, j.a), find(&mut root, j.b));
            root[a as usize] = b;
        }
        let home = find(&mut root, p.core_body);
        for k in 0..p.bodies.len() as u32 {
            let r = find(&mut root, k);
            self.group[k as usize] = r;
            self.loose[k as usize] = r != home;
        }
    }

    /// Where the cabin is and how it is turned, against the car as drawn.
    #[must_use]
    pub fn pose(&self) -> (Vec3, Quat) {
        let p = &self.pattern;
        if self.ajar.open.iter().all(|o| *o == 0.0) {
            return self.fit(&p.core, &vec![1.0; p.core.len()]);
        }
        let of: Vec<u32> = p.core.iter().copied().filter(|i| !self.is_ajar(p.body_of[*i as usize])).collect();
        self.fit(&of, &vec![1.0; of.len()])
    }

    /// The same by what has not been bent: a floor stove in from one side is still where its other
    /// side is.
    fn firm_pose(&self) -> (Vec3, Quat) {
        let p = &self.pattern;
        let of: Vec<u32> = (0..self.at.len() as u32)
            .filter(|&i| {
                let b = p.body_of[i as usize] as usize;
                p.bodies[b].frame == Frame::Sheet && !self.loose[b] && !self.is_ajar(b as u32)
            })
            .collect();
        let (mut at, mut q) = self.pose();
        for _ in 0..12 {
            let much: Vec<f32> = of.iter().map(|&i| 1.0 / (0.02 + (at + q * p.nodes[i as usize]).distance(self.at[i as usize])).powi(2)).collect();
            (at, q) = self.fit(&of, &much);
        }
        (at, q)
    }

    /// Lay the car as drawn over these nodes, as they count.
    fn fit(&self, of: &[u32], much: &[f32]) -> (Vec3, Quat) {
        let p = &self.pattern;
        let n: f32 = much.iter().sum();
        let (mut c, mut c0) = (Vec3::ZERO, Vec3::ZERO);
        for (&i, w) in of.iter().zip(much) {
            c += *w * self.at[i as usize];
            c0 += *w * p.nodes[i as usize];
        }
        (c, c0) = (c / n, c0 / n);
        let mut m = Mat3::ZERO;
        for (&i, w) in of.iter().zip(much) {
            let (a, o) = (*w * (self.at[i as usize] - c), p.nodes[i as usize] - c0);
            m += Mat3::from_cols(a * o.x, a * o.y, a * o.z);
        }
        let q = turn(&m, self.turned[p.core_body as usize], 30);
        (c - q * c0, q)
    }

    /// Speed of the cabin.
    #[must_use]
    pub fn cabin(&self) -> Vec3 {
        self.pattern.core.iter().map(|i| self.speed[*i as usize]).sum::<Vec3>() / self.pattern.core.len() as f32
    }

    /// Energy of motion.
    #[must_use]
    pub fn moving(&self) -> f32 {
        self.speed.iter().zip(&self.pattern.weight).map(|(v, w)| 0.5 * v.length_squared() / w).sum()
    }

    /// Is this part still there, and still on the car?
    #[must_use]
    pub fn holds(&self, part: usize) -> bool {
        let b = self.pattern.parts[part].body as usize;
        !self.gone[b] && !self.loose[b] && !self.taken[b]
    }

    /// Is this part with the car, however loose?
    #[must_use]
    pub fn aboard(&self, part: usize) -> bool {
        let b = self.pattern.parts[part].body as usize;
        !self.gone[b] && !self.taken[b]
    }

    /// Has this pane shattered?
    #[must_use]
    pub fn shattered(&self, part: usize) -> bool {
        self.gone[self.pattern.parts[part].body as usize]
    }

    /// Points and normals of everything drawn, as bent.
    #[must_use]
    pub fn skin(&self) -> (Vec<Vec3>, Vec<Vec3>) {
        in_live_pool(|| {
            let field = self.field();
            self.skin_with_field(&field)
        })
    }

    fn skin_with_field(&self, field: &[(Mat3, Vec3, f32, Vec3)]) -> (Vec<Vec3>, Vec<Vec3>) {
        let p = &self.pattern;
        let done: Vec<_> = p.parts.par_iter().map(|part| self.bent(field, part)).collect();
        let (mut points, mut normals) = (Vec::with_capacity(p.skin.points.len()), Vec::with_capacity(p.skin.points.len()));
        for (x, n) in done {
            points.extend(x);
            normals.extend(n);
        }
        (points, normals)
    }

    /// Turn, stretch, normal and shortening at each node.
    fn field(&self) -> Vec<(Mat3, Vec3, f32, Vec3)> {
        in_live_pool(|| self.field_here())
    }

    fn field_here(&self) -> Vec<(Mat3, Vec3, f32, Vec3)> {
        let p = &self.pattern;
        (0..self.at.len()).into_par_iter().with_min_len(64).map(|i| {
            if p.ring[i].is_empty() {
                let q = self.turned[p.body_of[i] as usize];
                return (Mat3::from_quat(q), q * Vec3::Y, 0.0, Vec3::Z);
            }
            let (mut now, mut was) = ([Vec3::ZERO; 8], [Vec3::ZERO; 8]);
            let n = p.ring[i].len();
            for (k, j) in p.ring[i].iter().enumerate() {
                now[k] = self.at[*j as usize] - self.at[i];
                was[k] = p.nodes[*j as usize] - p.nodes[i];
            }
            let (now, was) = (&now[..n], &was[..n]);
            // first the turn, with the old normal as a hint, then the stretch
            let q = turn(&squares(now, was, Vec3::ZERO, Vec3::ZERO), self.turned[p.body_of[i] as usize], 12);
            let up = q * p.out[i];
            let f = squares(now, was, up, p.out[i]) * p.square[i];
            // which way it has been pressed together most
            let g = f.transpose() * f;
            let mut best = (1.0f32, Vec3::Z);
            for w in was {
                let u = w.normalize_or_zero();
                let s = u.dot(g * u).max(0.0).sqrt();
                if s < best.0 {
                    best = (s, u);
                }
            }
            (f, up, best.0.clamp(0.25, 1.0), best.1)
        }).collect()
    }

    /// One part as bent: its points and their normals.
    fn bent(&self, field: &[(Mat3, Vec3, f32, Vec3)], part: &Part) -> (Vec<Vec3>, Vec<Vec3>) {
        let p = &self.pattern;
        let mine = part.points.start as usize..part.points.end as usize;
        let points: Vec<Vec3> = p.skin.points[mine.clone()].iter().zip(&p.skin.hang[mine.clone()]).map(|(q, (n, w))| {
            let q = &self.pressed(part.body, *q);
            let (mut at, mut up, mut deep) = (Vec3::ZERO, Vec3::ZERO, 0.0);
            for k in 0..4 {
                let i = n[k] as usize;
                let (f, u, s, d) = &field[i];
                at += w[k] * (self.at[i] + *f * (*q - p.nodes[i]));
                up += w[k] * *u;
                if *s > 0.0 && *s < 0.94 {
                    // the length that has gone is in the folds
                    let high = FOLD / std::f32::consts::PI * ((0.94 - s) / s).sqrt() * 0.8;
                    let wavy = |a: Vec3, by: f32| (q.dot(a) + by).sin();
                    let sway = wavy(Vec3::new(5.0, 7.0, 3.0), 0.0) + 0.5 * wavy(Vec3::new(-11.0, 6.0, 13.0), 1.0);
                    // no two folds are equally deep
                    let much = 0.55 + 0.45 * wavy(Vec3::new(13.0, -9.0, 8.0), 2.0) * wavy(Vec3::new(-4.0, 15.0, 11.0), 0.5);
                    let along = d.abs();
                    let turn = std::f32::consts::TAU / FOLD;
                    // sharp ridges and wide valleys, as sheet folds
                    let ridge = |x: f32| 1.0 - 2.0 * (0.5 * (x * turn + 1.5 * sway)).sin().abs();
                    let wave = along.x * ridge(q.x) + along.y * ridge(q.y) + along.z * ridge(q.z);
                    deep += w[k] * much * high.min(0.035) * wave;
                }
            }
            at + up.normalize_or_zero() * deep
        }).collect();
        let mut sum = vec![Vec3::ZERO; points.len()];
        for t in &p.skin.tris[part.tris.start as usize..part.tris.end as usize] {
            let t = t.map(|i| (i - part.points.start) as usize);
            let c = t.map(|i| points[i]);
            let n = (c[1] - c[0]).cross(c[2] - c[0]);
            t.iter().for_each(|i| sum[*i] += n);
        }
        let plain = p.plain();
        let normals = mine.zip(sum).map(|(i, sum)| {
            let (n, w) = &p.skin.hang[i];
            let f = &field[n[(0..4).max_by(|a, b| w[*a].total_cmp(&w[*b])).unwrap_or(0)] as usize].0;
            // keep the fine normal where nothing has folded
            let kept = (*f * p.skin.normals[i]).normalize_or_zero() - (*f * plain[i]).normalize_or_zero();
            (sum.normalize_or_zero() + kept).normalize_or(p.skin.normals[i])
        }).collect();
        (points, normals)
    }

    /// Is this node still part of the car?
    #[must_use]
    pub fn there(&self, node: usize) -> bool {
        let b = self.pattern.body_of[node] as usize;
        !self.gone[b] && !self.taken[b]
    }

    /// One over the kilograms a node stands for.
    #[must_use]
    pub fn lightness(&self, node: usize) -> f32 {
        self.pattern.weight[node]
    }

    /// Move a node in the middle of a step.
    pub fn shove(&mut self, node: usize, by: Vec3) {
        self.at[node] += by;
        self.speed[node] += by / self.tick;
    }

    /// Is it part of a casting, a wheel or a pane rather than of a sheet?
    #[must_use]
    pub fn solid(&self, node: usize) -> bool {
        self.pattern.bodies[self.pattern.body_of[node] as usize].frame == Frame::Solid
    }

    /// Mass, middle, speed, spin and inertia of all that still hangs together.
    fn motion(&self) -> (f32, Vec3, Vec3, Vec3, Mat3) {
        let p = &self.pattern;
        let own = || (0..self.at.len()).filter(|i| !self.loose[p.body_of[*i] as usize]).map(|i| (1.0 / p.weight[i], self.at[i], self.speed[i]));
        let (m, x, v) = own().fold((0.0f32, Vec3::ZERO, Vec3::ZERO), |(a, b, c), (m, x, v)| (a + m, b + m * x, c + m * v));
        let (mid, speed) = (x / m, v / m);
        let (mut whirl, mut about) = (Vec3::ZERO, Mat3::ZERO);
        for (m, x, v) in own() {
            let r = x - mid;
            whirl += m * r.cross(v - speed);
            about += m * (Mat3::from_diagonal(Vec3::splat(r.length_squared())) - Mat3::from_cols(r * r.x, r * r.y, r * r.z));
        }
        (m, mid, speed, about.inverse() * whirl, about)
    }

    /// Speed the car as a whole has at a point, and its mass.
    #[must_use]
    pub fn at_point(&self, p: Vec3) -> (Vec3, f32) {
        let (m, mid, v, spin, _) = self.motion();
        (v + spin.cross(p - mid), m)
    }

    /// How fast a push of one newton second along `n` at `p` swings that point round.
    #[must_use]
    pub fn swayed(&self, p: Vec3, n: Vec3) -> Vec3 {
        let (_, mid, _, _, about) = self.motion();
        let r = p - mid;
        (about.inverse() * r.cross(n)).cross(r)
    }

    /// Knock the car as a whole: newton seconds, and where.
    pub fn strike(&mut self, push: Vec3, at: Vec3) {
        let (m, mid, _, _, about) = self.motion();
        let (dv, dw) = (push / m, about.inverse() * (at - mid).cross(push));
        for i in 0..self.at.len() {
            if !self.loose[self.pattern.body_of[i] as usize] {
                self.speed[i] += dv + dw.cross(self.at[i] - mid);
            }
        }
    }

    /// Is this part to be drawn with the car?
    #[must_use]
    pub fn drawn(&self, part: usize) -> bool {
        let b = self.pattern.parts[part].body as usize;
        !self.gone[b] && !self.taken[b]
    }

    /// How a body stands: whole, bent or partly let go, or off.
    #[must_use]
    pub fn hold(&self, body: u32) -> Hold {
        if self.gone[body as usize] || self.taken[body as usize] {
            return Hold::Off;
        }
        let mut all = self.pattern.joints.iter().enumerate().filter(|(_, j)| j.a == body || j.b == body);
        if all.any(|(n, j)| self.long[j.from as usize] < 0.0 && !self.ajar.undone(n)) { Hold::Hanging } else { Hold::Fast }
    }

    /// How far, on average, the metal round a place on the unharmed car has moved, in metres.
    /// Only while the car stands where it was drawn.
    #[must_use]
    pub fn moved(&self, near: Vec3, reach: f32) -> f32 {
        let p = &self.pattern;
        let (mut sum, mut n) = (0.0, 0.0f32);
        for (i, x) in p.nodes.iter().enumerate() {
            if x.distance(near) < reach && !self.taken[p.body_of[i] as usize] && !self.is_ajar(p.body_of[i]) {
                sum += (self.at[i] - *x).length().min(1.0);
                n += 1.0;
            }
        }
        sum / n.max(1.0)
    }

    /// Which wheel a node belongs to, if it is still where that wheel is.
    #[must_use]
    pub fn tread(&self, node: usize) -> Option<usize> {
        let p = &self.pattern;
        let near = |k: usize| (self.at[node] - self.wheel(k).0).length() < 1.15 * p.tyre.0;
        (0..4).find(|&k| p.wheel_body[k] == p.body_of[node] && near(k))
    }

    /// Middle of a wheel and how it stands.
    #[must_use]
    pub fn wheel(&self, k: usize) -> (Vec3, Quat) {
        let p = &self.pattern;
        let b = &p.bodies[p.wheel_body[k] as usize];
        let r = b.from as usize..b.to as usize;
        let c = self.at[r.clone()].iter().sum::<Vec3>() / r.len() as f32;
        let q = self.turned[p.wheel_body[k] as usize];
        (c + q * (p.hubs[k] - b.middle), q)
    }

    /// Box round what is left of the car, in its own frame.
    #[must_use]
    pub fn bounds(&self) -> (Vec3, Vec3) {
        let p = &self.pattern;
        let mut own: Vec<Vec3> = self.at.iter().zip(&p.body_of).filter(|(_, b)| !self.taken[**b as usize] && !self.loose[**b as usize]).map(|x| *x.0).collect();
        // a strip of trim that sticks out does not make the car wider
        let few = own.len() / 80;
        let (mut lo, mut hi) = (Vec3::ZERO, Vec3::ZERO);
        for k in 0..3 {
            own.sort_by(|a, b| a[k].total_cmp(&b[k]));
            (lo[k], hi[k]) = own.get(few).zip(own.get(own.len() - 1 - few)).map_or((0.0, 0.0), |(a, b)| (a[k], b[k]));
        }
        (lo, hi)
    }

    /// Rip a body off whatever holds it.
    pub fn tear(&mut self, body: u32) {
        let p = std::sync::Arc::clone(&self.pattern);
        // a hood takes its frame along, a door its glass
        let near = p.bodies[body as usize].middle;
        let along = |k: u32| k == body || (k != p.core_body && !self.loose[k as usize] && p.bodies[k as usize].mass < 15.0 && p.bodies[k as usize].middle.distance(near) < 0.25);
        let cut: Vec<_> = p.joints.iter().filter(|j| along(j.a) != along(j.b)).map(|j| j.from as usize..j.to as usize).collect();
        for r in cut {
            if self.long[r.start] >= 0.0 {
                self.long[r].fill(-1.0);
                self.broken += 1;
            }
        }
        self.sort_out();
    }

    /// The crash is over: bring the car back into its own frame, and hand out what has flown off.
    /// With `all`, also what lies loose inside.
    pub fn settle(&mut self, all: bool) -> Settled {
        in_live_pool(|| self.settle_here(all))
    }

    fn settle_here(&mut self, all: bool) -> Settled {
        self.sort_out();
        let p = std::sync::Arc::clone(&self.pattern);
        let (at, turn) = self.firm_pose();
        // momentum of what still belongs together
        let (whole, mid, speed, spin, _) = self.motion();
        let mut kept = (whole, whole * speed);
        let mut off: Vec<Scrap> = vec![];
        let back = turn.inverse();
        let (lo, hi) = {
            let own = |i: usize| back * (self.at[i] - at);
            (0..self.at.len()).filter(|i| !self.loose[p.body_of[*i] as usize]).map(own).fold((Vec3::MAX, Vec3::MIN), |(l, h), x| (l.min(x), h.max(x)))
        };
        let mut groups: Vec<u32> = (0..p.bodies.len()).filter(|k| self.loose[*k] && !self.taken[*k] && !self.gone[*k]).map(|k| self.group[k]).collect();
        groups.sort_unstable();
        groups.dedup();
        let field = if groups.is_empty() { vec![] } else { self.field_here() };
        for g in groups {
            let of: Vec<u32> = (0..p.bodies.len() as u32).filter(|k| self.group[*k as usize] == g && !self.taken[*k as usize] && !self.gone[*k as usize]).collect();
            let (mut m, mut c, mut v) = (0.0, Vec3::ZERO, Vec3::ZERO);
            for i in of.iter().flat_map(|k| p.bodies[*k as usize].from..p.bodies[*k as usize].to) {
                let w = 1.0 / p.weight[i as usize];
                m += w;
                c += w * self.at[i as usize];
                v += w * self.speed[i as usize];
            }
            let (c, v) = (c / m, v / m);
            let own = back * (c - at);
            // (an engine may stand proud of a nose that has folded round it)
            let rim = if m > 60.0 { -0.45 } else { 0.05 };
            let inside = (own - lo).min_element() > rim && (hi - own).min_element() > rim;
            // small things slip out through the gaps; an engine off its mounts has nowhere to go
            let slips = (4.0 + m / 15.0).min(25.0);
            if !all && inside && (v - speed - spin.cross(c - mid)).length() < slips {
                kept = (kept.0 + m, kept.1 + m * v);
                continue;
            }
            let (mut whirl, mut about) = (Vec3::ZERO, Mat3::from_diagonal(Vec3::splat(1e-3 * m)));
            for i in of.iter().flat_map(|k| p.bodies[*k as usize].from..p.bodies[*k as usize].to) {
                let (w, r) = (1.0 / p.weight[i as usize], self.at[i as usize] - c);
                whirl += w * r.cross(self.speed[i as usize] - v);
                about += w * (Mat3::from_diagonal(Vec3::splat(r.length_squared())) - Mat3::from_cols(r * r.x, r * r.y, r * r.z));
            }
            let mut mesh = Skin::default();
            let mut parts = vec![];
            let (mut low, mut high) = (Vec3::MAX, Vec3::MIN);
            let bent: Vec<_> = p.parts.par_iter().enumerate().filter(|x| of.contains(&x.1.body)).map(|(n, part)| {
                let (mut points, mut normals) = self.bent(&field, part);
                points.iter_mut().for_each(|x| *x = back * (*x - c));
                normals.iter_mut().for_each(|x| *x = back * *x);
                let (low, high) = points.iter().fold((Vec3::MAX, Vec3::MIN), |(l, h), x| (l.min(*x), h.max(*x)));
                (n, part, points, normals, low, high)
            }).collect();
            for (n, part, points, normals, l, h) in bent {
                let (a, t) = (mesh.points.len() as u32, mesh.tris.len() as u32);
                (low, high) = (low.min(l), high.max(h));
                mesh.points.extend(points);
                mesh.normals.extend(normals);
                mesh.tris.extend(p.skin.tris[part.tris.start as usize..part.tris.end as usize].iter().map(|t| t.map(|i| i - part.points.start + a)));
                parts.push((n as u32, a..mesh.points.len() as u32, t..mesh.tris.len() as u32));
            }
            for k in &of {
                self.taken[*k as usize] = true;
            }
            off.push(Scrap { parts, bodies: of, mesh, at: c, turn, speed: v, spin: (about.inverse() * whirl).clamp_length_max(30.0), mass: m, low, high });
        }
        for (near, pair) in self.near.iter_mut().zip(&p.apart) {
            if self.taken[p.body_of[pair.0 as usize] as usize] || self.taken[p.body_of[pair.1 as usize] as usize] {
                *near = 0.0;
            }
        }
        for x in &mut self.at {
            *x = back * (*x - at);
        }
        for q in &mut self.turned {
            *q = (back * *q).normalize();
        }
        self.speed.fill(Vec3::ZERO);
        Settled { at, turn, speed: kept.1 / kept.0, spin, middle: mid, off }
    }
}

/// Step two cars side by side, `steps` times; after each step `meet` keeps them apart.
/// One that has been stepped already for this moment (`moves` false) only takes the pushes.
pub fn step_both(steps: usize, moves: [bool; 2], a: (&mut Wreck, &[(u32, Face)]), b: (&mut Wreck, &[(u32, Face)]), mut meet: impl FnMut(&mut Wreck, &mut Wreck) + Send) {
    if steps > 0 && moves == [true, true] {
        in_live_pool(|| step_both_parallel(steps, a, b, meet));
    } else {
        for _ in 0..steps {
            if moves[0] {
                a.0.step(a.1);
            }
            if moves[1] {
                b.0.step(b.1);
            }
            meet(a.0, b.0);
        }
    }
}

fn step_both_parallel(steps: usize, a: (&mut Wreck, &[(u32, Face)]), b: (&mut Wreck, &[(u32, Face)]), mut meet: impl FnMut(&mut Wreck, &mut Wreck) + Send) {
    for _ in 0..steps {
        rayon::join(|| a.0.step(a.1), || b.0.step(b.1));
        meet(a.0, b.0);
    }
}

/// How a body hangs on the car.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hold {
    Fast,
    Hanging,
    Off,
}

/// Something that has come off, with its own mesh round its middle.
#[derive(Clone, Debug)]
pub struct Scrap {
    /// Number of each part in [`Pattern::parts`], with its points and triangles in `mesh`.
    pub parts: Vec<(u32, std::ops::Range<u32>, std::ops::Range<u32>)>,
    pub bodies: Vec<u32>,
    pub mesh: Skin,
    pub at: Vec3,
    pub turn: Quat,
    pub speed: Vec3,
    pub spin: Vec3,
    pub mass: f32,
    /// Corners of the box round the mesh.
    pub low: Vec3,
    pub high: Vec3,
}

/// How the car stands after a crash.
#[derive(Clone, Debug)]
pub struct Settled {
    /// Where the origin of the drawing is, and how it is turned.
    pub at: Vec3,
    pub turn: Quat,
    /// Speed of the centre of mass, and where that is.
    pub speed: Vec3,
    pub spin: Vec3,
    pub middle: Vec3,
    pub off: Vec<Scrap>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kit::{Drives, Piece, metal};
    use crate::rig::Fix;
    use crate::shape::Mesh;
    use std::sync::Arc;

    fn test_plate(x0: f32, x1: f32, z0: f32, z1: f32, y: f32, nu: usize, nv: usize) -> Mesh {
        Mesh::grid(nu, nv, move |u, v| Vec3::new(x0 + (x1 - x0) * u, y, z0 + (z1 - z0) * v))
    }

    fn test_box(mid: Vec3, half: Vec3) -> Mesh {
        let mut m = Mesh::default();
        for (a, u, v) in [(Vec3::X, Vec3::Y, Vec3::Z), (Vec3::Y, Vec3::Z, Vec3::X), (Vec3::Z, Vec3::X, Vec3::Y)] {
            for s in [1.0_f32, -1.0] {
                let g = Mesh::grid(2, 2, |p, q| {
                    mid + u * ((p * 2.0 - 1.0) * half.dot(u))
                        + v * ((q * 2.0 - 1.0) * half.dot(v))
                        + a * (half.dot(a) * s)
                });
                m.add(&if s > 0.0 { g } else { g.flipped() });
            }
        }
        m.weld(1e-5)
    }

    fn test_car_parts() -> (Vec<Piece>, Vec<Fix>) {
        let steel = metal(2.2e8, 3.6e8, 0.35);
        let sheet = |name: &str, mesh: Mesh, finish: Finish, thick: f32, mass: f32| Piece {
            name: name.into(),
            mesh,
            finish,
            sheet: thick,
            mass,
            stage: 0,
            role: Role::Sheet(steel.clone()),
            cage: None,
        };
        let tyre = |name: &str, wheel: &str, mid: Vec3| Piece {
            name: name.into(),
            mesh: test_box(mid, Vec3::new(0.10, 0.28, 0.28)),
            finish: Finish::Tyre,
            sheet: 0.0,
            mass: 20.0,
            stage: 0,
            role: Role::Lump(wheel.into(), true),
            cage: None,
        };
        let pieces = vec![
            sheet("floor", test_plate(-0.65, 0.65, -1.10, 1.10, 0.35, 8, 14), Finish::Under, 0.0012, 120.0),
            sheet("nose", test_plate(-0.60, 0.60, 1.05, 1.75, 0.35, 8, 6), Finish::Paint, 0.0009, 35.0),
            sheet("hood", test_plate(-0.55, 0.55, 1.05, 1.70, 0.42, 8, 6), Finish::Paint, 0.0008, 18.0),
            sheet("bumper", test_plate(-0.60, 0.60, 1.72, 1.98, 0.35, 8, 3), Finish::Paint, 0.0010, 16.0),
            sheet("wing left", Mesh::grid(4, 14, |u, v| Vec3::new(0.65, 0.35 + 0.35 * u, -0.90 + 2.40 * v)), Finish::Paint, 0.0008, 22.0),
            sheet("wing right", Mesh::grid(4, 14, |u, v| Vec3::new(-0.65, 0.35 + 0.35 * u, -0.90 + 2.40 * v)), Finish::Paint, 0.0008, 22.0),
            sheet("roof", test_plate(-0.65, 0.65, -0.80, 0.60, 0.70, 8, 8), Finish::Paint, 0.0008, 25.0),
            tyre("front tyre left", "front wheel left", Vec3::new(0.75, 0.30, 1.00)),
            tyre("front tyre right", "front wheel right", Vec3::new(-0.75, 0.30, 1.00)),
            tyre("rear tyre left", "rear wheel left", Vec3::new(0.75, 0.30, -1.00)),
            tyre("rear tyre right", "rear wheel right", Vec3::new(-0.75, 0.30, -1.00)),
        ];
        let fixes = vec![
            Fix::Seam { a: "nose".into(), b: "floor".into(), reach: 0.15, pitch: 0.20, strength: 20_000.0 },
            Fix::Pin { a: "hood".into(), b: "nose".into(), at: Vec3::new(0.55, 0.42, 1.05), strength: 12_000.0, bridge: 0.36 },
            Fix::Pin { a: "hood".into(), b: "nose".into(), at: Vec3::new(-0.55, 0.42, 1.05), strength: 12_000.0, bridge: 0.36 },
            Fix::Pin { a: "bumper".into(), b: "nose".into(), at: Vec3::new(0.45, 0.35, 1.72), strength: 10_000.0, bridge: 0.36 },
            Fix::Pin { a: "bumper".into(), b: "nose".into(), at: Vec3::new(-0.45, 0.35, 1.72), strength: 10_000.0, bridge: 0.36 },
            Fix::Seam { a: "wing left".into(), b: "floor".into(), reach: 0.15, pitch: 0.25, strength: 20_000.0 },
            Fix::Seam { a: "wing right".into(), b: "floor".into(), reach: 0.15, pitch: 0.25, strength: 20_000.0 },
            Fix::Seam { a: "roof".into(), b: "wing left".into(), reach: 0.15, pitch: 0.25, strength: 20_000.0 },
            Fix::Seam { a: "roof".into(), b: "wing right".into(), reach: 0.15, pitch: 0.25, strength: 20_000.0 },
            Fix::Pin { a: "front tyre left".into(), b: "floor".into(), at: Vec3::new(0.65, 0.30, 1.00), strength: 40_000.0, bridge: 0.36 },
            Fix::Pin { a: "front tyre right".into(), b: "floor".into(), at: Vec3::new(-0.65, 0.30, 1.00), strength: 40_000.0, bridge: 0.36 },
            Fix::Pin { a: "rear tyre left".into(), b: "floor".into(), at: Vec3::new(0.65, 0.30, -1.00), strength: 40_000.0, bridge: 0.36 },
            Fix::Pin { a: "rear tyre right".into(), b: "floor".into(), at: Vec3::new(-0.65, 0.30, -1.00), strength: 40_000.0, bridge: 0.36 },
        ];
        (pieces, fixes)
    }

    fn test_car(make: fn() -> (Vec<Piece>, Vec<Fix>)) -> Car {
        Car {
            name: "test-rig",
            trim: Trim { paint: [0.4; 3], second: [1.0; 3], metal: 0.5, seats: [0.2; 3], carpet: [0.1; 3] },
            weighs: 338.0,
            drives: Drives { low: false, top_speed: 45.0, to_sixty: 9.0, grip: 1.0, front_drive: 0.0, redline_rpm: 5500.0, drag_area: 0.65, spring: 30_000.0 },
            make,
        }
    }

    fn assert_vec3_bits(a: Vec3, b: Vec3, label: &str) {
        assert!(a.is_finite() && b.is_finite(), "{label}: non-finite {a:?} vs {b:?}");
        assert_eq!(
            [a.x.to_bits(), a.y.to_bits(), a.z.to_bits()],
            [b.x.to_bits(), b.y.to_bits(), b.z.to_bits()],
            "{label}: {a:?} != {b:?}"
        );
    }

    fn assert_quat_bits(a: Quat, b: Quat, label: &str) {
        assert!(a.is_finite() && b.is_finite(), "{label}: non-finite {a:?} vs {b:?}");
        assert_eq!(
            [a.x.to_bits(), a.y.to_bits(), a.z.to_bits(), a.w.to_bits()],
            [b.x.to_bits(), b.y.to_bits(), b.z.to_bits(), b.w.to_bits()],
            "{label}: {a:?} != {b:?}"
        );
    }

    #[test]
    fn live_pool_matches_single_thread_bit_exact() {
        let pat = Arc::new(Pattern::new(&test_car(test_car_parts)));
        assert!(pat.nodes() > 64, "fixture should exceed field min_len(64), got {}", pat.nodes());

        let one = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .thread_name(|idx| format!("crumple-ref-{idx}"))
            .build()
            .expect("build 1-thread reference pool");

        let make_pair = || {
            let mut a = Wreck::new(Arc::clone(&pat));
            a.place(Vec3::ZERO, Quat::IDENTITY, Vec3::Z * 14.0, Vec3::ZERO);
            let mut b = Wreck::new(Arc::clone(&pat));
            b.place(
                Vec3::new(0.05, 0.0, 2.0 * pat.bounds.1.z + 0.02),
                Quat::from_rotation_y(std::f32::consts::PI),
                Vec3::NEG_Z * 12.0,
                Vec3::ZERO,
            );
            (a, b)
        };

        let wall_a = Face { whose: Whose::World, at: Vec3::Z * (pat.bounds.1.z - 0.01), normal: Vec3::NEG_Z, velocity: Vec3::ZERO, friction: 0.5 };
        let wall_b = Face { whose: Whose::World, at: Vec3::Z * (pat.bounds.1.z + 0.03), normal: Vec3::Z, velocity: Vec3::ZERO, friction: 0.5 };
        let faces_a: Vec<(u32, Face)> = (0..pat.nodes() as u32).map(|i| (i, wall_a)).collect();
        let faces_b: Vec<(u32, Face)> = (0..pat.nodes() as u32).map(|i| (i, wall_b)).collect();

        let meet = |x: &mut Wreck, y: &mut Wreck| {
            let n = x.at.len().min(y.at.len());
            for i in 0..n {
                let d = y.at[i] - x.at[i];
                let l2 = d.length_squared();
                if l2 > 1e-8 && l2 < 0.04 {
                    let l = l2.sqrt();
                    let push = d * ((0.2 - l) * 0.25 / l);
                    x.shove(i, -push);
                    y.shove(i, push);
                }
            }
        };

        let (mut w1a, mut w1b) = make_pair();
        let (mut w2a, mut w2b) = make_pair();

        one.install(|| step_both_parallel(30, (&mut w1a, &faces_a), (&mut w1b, &faces_b), meet));
        step_both(30, [true, true], (&mut w2a, &faces_a), (&mut w2b, &faces_b), meet);

        assert!(w1a.eaten > 0.0, "fixture must actually deform during crash");
        assert_eq!(w1a.eaten.to_bits(), w2a.eaten.to_bits(), "step_both a.eaten mismatch");
        assert_eq!(w1b.eaten.to_bits(), w2b.eaten.to_bits(), "step_both b.eaten mismatch");
        for i in 0..w1a.at.len() {
            assert_vec3_bits(w1a.at[i], w2a.at[i], "step_both a.at");
            assert_vec3_bits(w1a.speed[i], w2a.speed[i], "step_both a.speed");
            assert_vec3_bits(w1b.at[i], w2b.at[i], "step_both b.at");
            assert_vec3_bits(w1b.speed[i], w2b.speed[i], "step_both b.speed");
        }

        // Single-mover step_both runs sequentially on the caller thread without entering live_pool.
        let (mut w_seq_a, mut w_seq_b) = make_pair();
        let caller_id = std::thread::current().id();
        let mut meet_thread = None;
        let b_before = w_seq_b.at.clone();
        step_both(4, [true, false], (&mut w_seq_a, &faces_a), (&mut w_seq_b, &faces_b), |_, _| {
            meet_thread = Some(std::thread::current().id());
        });
        assert_eq!(meet_thread, Some(caller_id), "single-mover step_both must stay on caller thread");
        assert_eq!(w_seq_b.at, b_before, "non-moving car must not step when moves[1] is false");

        // Wreck::skin bit-exact parity (1-thread reference vs live_pool).
        let (pts1, nrm1) = one.install(|| {
            let field = w1a.field_here();
            w1a.skin_with_field(&field)
        });
        let (pts2, nrm2) = w2a.skin();
        assert!(!pts1.is_empty());
        assert_eq!(pts1.len(), pts2.len());
        assert_eq!(nrm1.len(), nrm2.len());
        for (a, b) in pts1.iter().zip(&pts2) {
            assert_vec3_bits(*a, *b, "skin points");
        }
        for (a, b) in nrm1.iter().zip(&nrm2) {
            assert_vec3_bits(*a, *b, "skin normals");
        }

        // Wreck::settle bit-exact parity with multiple detached panels.
        let hood = pat.body(&["hood"]).expect("hood body");
        let bumper = pat.body(&["bumper"]).expect("bumper body");
        w1a.tear(hood);
        w1a.tear(bumper);
        w2a.tear(hood);
        w2a.tear(bumper);

        let s1 = one.install(|| w1a.settle_here(true));
        let s2 = w2a.settle(true);
        assert!(s1.off.len() >= 2, "expected at least hood and bumper scraps, got {}", s1.off.len());
        assert_eq!(s1.off.len(), s2.off.len());
        assert_vec3_bits(s1.at, s2.at, "settled.at");
        assert_quat_bits(s1.turn, s2.turn, "settled.turn");
        assert_vec3_bits(s1.speed, s2.speed, "settled.speed");
        assert_vec3_bits(s1.spin, s2.spin, "settled.spin");
        assert_vec3_bits(s1.middle, s2.middle, "settled.middle");
        for (a, b) in w1a.at.iter().zip(&w2a.at) {
            assert_vec3_bits(*a, *b, "post-settle wreck.at");
        }
        for (a, b) in s1.off.iter().zip(&s2.off) {
            assert_eq!(a.parts, b.parts);
            assert_eq!(a.bodies, b.bodies);
            assert_vec3_bits(a.at, b.at, "scrap.at");
            assert_quat_bits(a.turn, b.turn, "scrap.turn");
            assert_vec3_bits(a.speed, b.speed, "scrap.speed");
            assert_vec3_bits(a.spin, b.spin, "scrap.spin");
            assert_eq!(a.mass.to_bits(), b.mass.to_bits(), "scrap.mass");
            assert_vec3_bits(a.low, b.low, "scrap.low");
            assert_vec3_bits(a.high, b.high, "scrap.high");
            assert_eq!(a.mesh.tris, b.mesh.tris);
            assert_eq!(a.mesh.points.len(), b.mesh.points.len());
            assert_eq!(a.mesh.normals.len(), b.mesh.normals.len());
            for (p1, p2) in a.mesh.points.iter().zip(&b.mesh.points) {
                assert_vec3_bits(*p1, *p2, "scrap.mesh.points");
            }
            for (n1, n2) in a.mesh.normals.iter().zip(&b.mesh.normals) {
                assert_vec3_bits(*n1, *n2, "scrap.mesh.normals");
            }
        }
    }

    #[test]
    fn pattern_new_respects_caller_pool() {
        fn make_asserting_caller_pool() -> (Vec<Piece>, Vec<Fix>) {
            assert_eq!(
                std::thread::current().name(),
                Some("caller-cook-test-0"),
                "Pattern::new escaped caller-installed Rayon pool"
            );
            test_car_parts()
        }

        let caller = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .thread_name(|idx| format!("caller-cook-test-{idx}"))
            .build()
            .expect("build caller pool");

        caller.install(|| {
            let outer_id = std::thread::current().id();
            assert_eq!(std::thread::current().name(), Some("caller-cook-test-0"));

            let (inner_id, inner_name, par_names) = in_cook_pool(|| {
                let id = std::thread::current().id();
                let name = std::thread::current().name().unwrap_or("").to_owned();
                let par: Vec<String> = (0..16)
                    .into_par_iter()
                    .with_max_len(1)
                    .map(|_| std::thread::current().name().unwrap_or("").to_owned())
                    .collect();
                (id, name, par)
            });

            assert_eq!(inner_id, outer_id, "in_cook_pool must stay on caller thread");
            assert_eq!(inner_name, "caller-cook-test-0");
            assert!(
                par_names.iter().all(|n| n == "caller-cook-test-0"),
                "parallel work inside in_cook_pool escaped caller pool: {par_names:?}"
            );

            let pat = Pattern::new(&test_car(make_asserting_caller_pool));
            assert!(pat.nodes() > 0);
            assert_eq!(std::thread::current().id(), outer_id);
        });
    }

    #[test]
    fn dedicated_single_thread_pools_isolate_from_global_rayon_pool() {
        let caller_id = std::thread::current().id();
        let global_ids: Vec<std::thread::ThreadId> =
            rayon::broadcast(|_| std::thread::current().id());
        assert!(
            !global_ids.is_empty(),
            "global Rayon pool should report at least one worker thread"
        );

        let live_one = build_dedicated_pool(1, "crumple-live")
            .expect("build dedicated 1-thread live pool");
        let cook_one = build_dedicated_pool(1, "crumple-cook")
            .expect("build dedicated 1-thread cook pool");

        let (live_num_threads, live_id, live_nested_id, live_name, live_par_ids) =
            run_in_live(Some(&live_one), || {
                let n = rayon::current_num_threads();
                let id = std::thread::current().id();
                let nested_id = run_in_live(Some(&live_one), || std::thread::current().id());
                let name = std::thread::current().name().unwrap_or("").to_owned();
                let par: Vec<std::thread::ThreadId> = (0..16)
                    .into_par_iter()
                    .with_max_len(1)
                    .map(|_| std::thread::current().id())
                    .collect();
                (n, id, nested_id, name, par)
            });
        assert_eq!(live_num_threads, 1);
        assert_eq!(live_name, "crumple-live-0");
        assert_eq!(live_nested_id, live_id);
        assert_ne!(live_id, caller_id);
        assert!(
            !global_ids.contains(&live_id),
            "1-thread live pool must not run on a global Rayon worker"
        );
        assert!(
            live_par_ids.iter().all(|&id| id == live_id),
            "par_iter inside 1-thread live pool escaped dedicated worker"
        );

        let (cook_num_threads, cook_id, cook_nested_id, cook_name, cook_par_ids) =
            run_in_cook(Some(&cook_one), || {
                let n = rayon::current_num_threads();
                let id = std::thread::current().id();
                let nested_id = run_in_cook(Some(&cook_one), || std::thread::current().id());
                let name = std::thread::current().name().unwrap_or("").to_owned();
                let par: Vec<std::thread::ThreadId> = (0..16)
                    .into_par_iter()
                    .with_max_len(1)
                    .map(|_| std::thread::current().id())
                    .collect();
                (n, id, nested_id, name, par)
            });
        assert_eq!(cook_num_threads, 1);
        assert_eq!(cook_name, "crumple-cook-0");
        assert_eq!(cook_nested_id, cook_id);
        assert_ne!(cook_id, caller_id);
        assert!(
            !global_ids.contains(&cook_id),
            "1-thread cook pool must not run on a global Rayon worker"
        );
        assert!(
            cook_par_ids.iter().all(|&id| id == cook_id),
            "par_iter inside 1-thread cook pool escaped dedicated worker"
        );
    }
}
