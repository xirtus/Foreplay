// SPDX-License-Identifier: GPL-3.0-only
//! Animals on foot: cats round the harbour and in the hill town, deer between the forest and the
//! water, hares in the meadows and a fox. Fauna grows them, Instinct walks them, and Eris lives
//! their days: when each is hungry, thirsty, tired or afraid, and where it goes for it. Only where
//! they live, and how what Eris decides is done on this ground, is said here.

use super::DynDraw;
use super::birds::{Fright, Held, bent};
use super::world::IslandWorld;
use crate::cave::file;
use crate::cooked;
use crate::layout::{CELL as CELL_OF_LAND, EXT_X, EXT_Z, Layout};
use crate::mesh::{Mesh, Vertex, mat};
use bevy_math::{Quat, Vec2, Vec3};
use foreplay_eris::living::land::{Land, PlaceKind, Spot};
use foreplay_eris::living::life::{Act, HOUR, Id, Species};
use foreplay_eris::living::world::World as Life;
use foreplay_fauna::{Body, Eyeball, Head, Intent, Plan, Walker, WalkerTemplate, fur, house};
use foreplay_gameplay::WorldQuery;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::f32::consts::{PI, TAU};
use std::sync::{Arc, OnceLock};

/// Seconds in a step.
pub const STEP: f32 = 1.0 / 60.0;
/// A day of theirs is an hour at the screen.
const HASTE: f32 = 24.0;
/// Those further off than this (m) wait until somebody comes.
const AWAY: f32 = 150.0;
/// Nearer than this, for each metre of hip height, single locks of fur stand off the skin; from
/// `FAR` on a plainer body does.
const FURRY: f32 = 16.0;
const FAR: f32 = 45.0;
/// Further than this in one step (m) nobody walks: it was put there.
const PUT: f32 = 0.6;
/// Side of a cell when a way is looked for (m), and how many are looked at.
const CELL: f32 = 1.25;
const LOOKS: usize = 2600;

/// What animals of one kind have in common.
struct Kind {
    called: &'static str,
    species: Species,
    plan: fn() -> Plan,
    /// Its smallest detail (m), and locks of fur.
    fine: f32,
    locks: usize,
    /// How near somebody may come (m), and how fast it walks and runs (m/s).
    shy: f32,
    walk: f32,
    run: f32,
}

const KINDS: [Kind; 8] = [
    Kind { called: "doe", species: Species::Deer, plan: || Plan::deer(3), fine: 0.007, locks: 0, shy: 14.0, walk: 1.15, run: 8.0 },
    Kind { called: "buck", species: Species::Deer, plan: || Plan::buck(5), fine: 0.007, locks: 0, shy: 16.0, walk: 1.15, run: 8.0 },
    Kind { called: "hare", species: Species::Rabbit, plan: || Plan::hare(7, 0.0), fine: 0.0024, locks: 14_000, shy: 7.0, walk: 0.6, run: 7.0 },
    Kind { called: "fox", species: Species::Fox, plan: || Plan::fox(4), fine: 0.0045, locks: 34_000, shy: 13.0, walk: 0.95, run: 9.0 },
    cat("shorthair cat", || Plan::house_cat(&(&house::SHORTHAIR).into(), 11)),
    cat("red tabby cat", || Plan::house_cat(&(&house::RED_TABBY).into(), 12)),
    cat("calico cat", || Plan::house_cat(&(&house::CALICO).into(), 13)),
    cat("tuxedo cat", || Plan::house_cat(&(&house::TUXEDO).into(), 14)),
];
const DOE: usize = 0;
const BUCK: usize = 1;
const HARE: usize = 2;
const FOX: usize = 3;
const CATS: [usize; 4] = [4, 5, 6, 7];

const fn cat(called: &'static str, plan: fn() -> Plan) -> Kind {
    // they know people, and only make way
    Kind { called, species: Species::Cat, plan, fine: 0.0032, locks: 26_000, shy: 1.3, walk: 0.62, run: 4.2 }
}

// The same species can have different skeletons and coats. Share within
// one exact plan, including across separate herds and subsequent visits.
fn templates() -> &'static [WalkerTemplate] {
    static PLANS: OnceLock<Vec<WalkerTemplate>> = OnceLock::new();
    PLANS.get_or_init(|| KINDS.iter().map(|k| WalkerTemplate::new((k.plan)())).collect())
}

fn plan(kind: usize) -> &'static Plan {
    templates()[kind].plan()
}

/// A body at rest, for the picture.
struct Dress {
    held: Arc<Held>,
    rest: Vec<Vec3>,
}

/// In fur, in its skin, and from afar.
type Wardrobe = [Arc<Dress>; 3];

/// Grown once in the background: the first cat walks a few seconds into the game.
static BODIES: [OnceLock<Wardrobe>; KINDS.len()] = [const { OnceLock::new() }; KINDS.len()];

fn grow_all() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let waits = std::env::var_os("FP_WAIT_MODELS").is_some();
        let work = move || {
            // the other cores belong to the game, unless it stands and waits
            if waits { load_and_grow() } else { foreplay_fauna::on_cores(2, load_and_grow) }
        };
        let thread = std::thread::Builder::new().name("animals".into()).spawn(work);
        if waits {
            if let Ok(t) = thread {
                let _ = t.join();
            }
        }
    });
}

/// A change to the mesh generator, eyes, hair, shader inputs, plan (including
/// coat and seed), or requested detail must invalidate the entire wardrobe.
/// Reading the plan avoids growing a separate animal just to probe the cache.
fn body_key(plan: &Plan, fine: f32, locks: usize) -> u64 {
    let key = file::hash(0, env!("FP_ANIMAL_COOK_ID").as_bytes());
    let key = file::hash(key, &fine.to_le_bytes());
    let key = file::hash(key, &(locks as u64).to_le_bytes());
    file::hash(key, format!("{plan:?}").as_bytes())
}

/// A missing deer must not hide a cached fox or cat. Publish each hit as
/// soon as it decodes, then grow only the missing kinds in their usual order.
fn stream_bodies<T>(slots: &[OnceLock<T>], mut load: impl FnMut(usize) -> Option<T>, mut grow: impl FnMut(usize) -> T) {
    for (k, slot) in slots.iter().enumerate() {
        if slot.get().is_none() && let Some(body) = load(k) {
            slot.get_or_init(|| body);
        }
    }
    for (k, slot) in slots.iter().enumerate() {
        slot.get_or_init(|| grow(k));
    }
}

fn load_and_grow() {
    const MAX_BYTES: usize = 256 << 20;
    let named = !cfg!(test) || std::env::var_os("FP_CACHE_DIR").is_some();
    let dir = file::folder().filter(|_| named);
    let entries: [_; KINDS.len()] = std::array::from_fn(|k| {
        let kind = &KINDS[k];
        dir.as_ref().map(|d| (d, format!("island-animal-{k}-"), body_key(plan(k), kind.fine, kind.locks)))
    });
    stream_bodies(
        &BODIES,
        |k| {
            let (dir, name, key) = entries[k].as_ref()?;
            unpack(&cooked::load(dir, name, *key, MAX_BYTES)?)
        },
        |k| {
            let (kind, t) = (&KINDS[k], std::time::Instant::now());
            let all = grow_dresses(plan(k), kind.fine, kind.locks);
            crate::load_log::note(&format!("[animals] {} grown in {:.1} s", kind.called, t.elapsed().as_secs_f32()));
            if let Some((dir, name, key)) = &entries[k] {
                let bytes = pack(&all);
                if bytes.len() <= MAX_BYTES
                    && let Err(e) = cooked::store(dir, name, *key, &bytes)
                {
                    crate::load_log::note(&format!("[animals] not kept: {e}"));
                }
            }
            all
        },
    );
}

fn grow_dresses(plan: &Plan, fine: f32, locks: usize) -> Wardrobe {
    let body = plan.grow(fine);
    let skin = Arc::new(Dress::new(&body));
    // A deer has no separate fur locks. Its two identical draws can keep
    // the same rest joints, vertex buffer and GPU skin source.
    let furry = if locks == 0 { skin.clone() } else { Arc::new(Dress::new(&body.furred(locks))) };
    drop(body);
    [furry, skin, Arc::new(Dress::new(&plan.grow(fine * 2.6)))]
}

/// One byte records whether fur and skin share a draw. Then the lengths
/// of the lists and the lists themselves at full precision.
fn pack(all: &Wardrobe) -> Vec<u8> {
    let shared = Arc::ptr_eq(&all[0], &all[1]);
    let mut out = vec![u8::from(shared)];
    for d in &all[usize::from(shared)..] {
        let m = &d.held.mesh;
        let rest: Vec<[f32; 3]> = d.rest.iter().map(|p| p.to_array()).collect();
        let (bones, weights): (Vec<[u32; 4]>, Vec<[f32; 4]>) = d.held.bones.iter().copied().unzip();
        for part in [bytemuck::cast_slice(&m.vertices), bytemuck::cast_slice(&m.indices), bytemuck::cast_slice(&bones), bytemuck::cast_slice(&weights), bytemuck::cast_slice::<_, u8>(&rest)] {
            out.extend_from_slice(&(part.len() as u64).to_le_bytes());
            out.extend_from_slice(part);
        }
    }
    out
}

fn unpack(bytes: &[u8]) -> Option<Wardrobe> {
    fn list<T: bytemuck::Pod>(b: &mut &[u8]) -> Option<Vec<T>> {
        let (n, rest) = b.split_at_checked(8)?;
        let (part, rest) = rest.split_at_checked(u64::from_le_bytes(n.try_into().ok()?).try_into().ok()?)?;
        *b = rest;
        (part.len() % size_of::<T>() == 0).then(|| bytemuck::pod_collect_to_vec(part))
    }
    let (&shared, mut b) = bytes.split_first()?;
    if shared > 1 { return None; }
    let mut one = || {
        let mesh = Arc::new(Mesh { vertices: list(&mut b)?, indices: list(&mut b)? });
        let joints = list::<[u32; 4]>(&mut b)?;
        let weights = list::<[f32; 4]>(&mut b)?;
        let rest: Vec<_> = list::<[f32; 3]>(&mut b)?.into_iter().map(Vec3::from).collect();
        if mesh.indices.len() % 3 != 0 || mesh.indices.iter().any(|&i| i as usize >= mesh.vertices.len())
            || joints.len() != mesh.vertices.len() || weights.len() != joints.len()
            || joints.iter().flatten().any(|&i| i as usize >= rest.len())
        {
            return None;
        }
        let bones = joints.into_iter().zip(weights).collect();
        Some(Arc::new(Dress { held: Arc::new(Held { mesh, bones }), rest }))
    };
    let furry = one()?;
    let skin = if shared == 1 { furry.clone() } else { one()? };
    let far = one()?;
    b.is_empty().then_some([furry, skin, far])
}

impl Dress {
    fn new(body: &Body) -> Self {
        let mut vertices: Vec<Vertex> = body
            .vertices
            .iter()
            .map(|v| Vertex {
                pos: v.pos.to_array(),
                normal: v.normal.to_array(),
                color: [v.colour.x, v.colour.y, v.colour.z, v.rough],
                mat: mat::COAT,
                // how long the hair is
                uv: [0.0, v.hair.max(0.0)],
                ao: 1.0,
                ..Vertex::default()
            })
            .collect();
        // each corner of a lock knows where in it it is
        for range in &body.locks {
            for i in range.clone() {
                let (lock, corner) = ((i - range.start) / 7, ((i - range.start) % 7) as usize);
                let own = (lock.wrapping_mul(0x9E37_79B9) >> 26) as f32;
                let v = &mut vertices[i as usize];
                (v.uv, v.aux) = ([2.0 * own + fur::ALONG[corner], fur::ACROSS[corner]], 1.0);
            }
        }
        for eye in &body.eyes {
            let paint = iris(eye);
            for &i in &body.indices[eye.indices.clone()] {
                paint(&mut vertices[i as usize]);
            }
        }
        let mesh = Arc::new(Mesh { vertices, indices: body.indices.clone() });
        let bones = body.vertices.iter().map(|v| (v.bones.map(u32::from), v.weights)).collect();
        Self { held: Arc::new(Held { mesh, bones }), rest: body.rest.clone() }
    }
}

/// The ball of an eye: where on the iris a corner lies, its colours, and the pupil's shape.
fn iris(eye: &Eyeball) -> impl Fn(&mut Vertex) + '_ {
    let a = foreplay_eyes::EyeRecipe::animal(eye.who, 0).anatomy;
    let [x, y] = a.pupil_shape.map(|k| (k * a.pupil_radius / a.limbus_radius).clamp(0.02, 0.99));
    let across = eye.up.cross(eye.gaze).normalize();
    let axes = [across, eye.gaze.cross(across), eye.gaze];
    let radius = eye.radius * a.limbus_radius / a.globe_radius;
    let inner = eye.who.glance(x.max(y).min(0.88) + 0.01, 0.0);
    // the outer colour as three times five bits, and the pupil as two times six
    let five = |c: f32| (c.clamp(0.0, 1.0).sqrt() * 31.0).round();
    let outer = eye.who.glance(0.9, 0.0);
    let color = [inner.x, inner.y, inner.z, (x * 63.0).round() * 64.0 + (y * 63.0).round()];
    let aux = 10.0 + five(outer.x) * 1024.0 + five(outer.y) * 32.0 + five(outer.z);
    move |v: &mut Vertex| {
        let d = Vec3::from(v.pos) - eye.at;
        let [px, py, out] = axes.map(|k| d.dot(k));
        let off = px.hypot(py).max(1e-9);
        // round the back of the ball it goes on growing
        let far = if out < 0.0 { 2.0 * d.length() - off } else { off };
        let k = far / off / radius;
        v.uv = [px * k, py * k];
        v.color = color;
        v.aux = aux;
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Doing {
    Standing,
    Going,
    Grazing,
    Drinking,
    Resting,
    Fleeing,
}

struct Beast {
    kind: usize,
    id: Id,
    walker: Walker,
    /// What Eris last sent it to do, and where.
    order: (Act, u32),
    way: Vec<Vec2>,
    doing: Doing,
    /// Seconds it has been at this, and since something frightened it.
    since: f32,
    calm: f32,
    /// Until when its head stays down or up, and which.
    beat: (f32, bool),
    dice: u32,
    /// Its bones and its middle in the last two steps.
    seen: [Vec<(Quat, Vec3)>; 2],
    at: [Vec3; 2],
}

/// Those who live in one part of the island.
struct Herd {
    life: Life,
    beasts: Vec<Beast>,
    /// Seconds that Eris has not lived yet.
    due: f32,
}

/// All animals on foot.
#[derive(Default)]
pub struct Beasts {
    herds: Vec<Herd>,
    time: f32,
}

impl std::fmt::Debug for Beasts {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Beasts").field("all", &self.many()).finish()
    }
}

struct Dice(u32);

impl Dice {
    fn roll(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (self.0 >> 8) as f32 / (1u32 << 24) as f32
    }
}

/// The land as somebody on four feet sees it.
struct Feet<'a, 'w> {
    world: &'a IslandWorld<'w>,
    /// Half as wide as it needs (m), and the step it climbs.
    wide: f32,
    climbs: f32,
}

impl Feet<'_, '_> {
    /// How high the ground is for one whose feet are at height `y`.
    fn ground(&self, p: Vec2, y: f32) -> f32 {
        self.world.ground_below(Vec3::new(p.x, y + 0.6, p.y))
    }

    /// The height of the next place, if it can go on to it from the one at height `y`.
    fn next(&self, to: Vec2, y: f32) -> Option<f32> {
        let g = self.ground(to, y);
        let dry = g > 0.35 && over_water(self.world.lay, to) > 0.05 && self.world.calm_water(Vec3::new(to.x, g + 0.1, to.y), 0.0).is_none_or(|w| w < g + 0.08);
        ((g - y).abs() < self.climbs && dry && !self.world.blocked(Vec3::new(to.x, g + 0.1, to.y), self.wide)).then_some(g)
    }

    fn straight(&self, from: Vec3, to: Vec2) -> bool {
        let a = xz(from);
        let n = (a.distance(to) / 0.45).ceil().max(1.0) as usize;
        let mut y = from.y;
        (1..=n).all(|k| self.next(a.lerp(to, k as f32 / n as f32), y).is_some_and(|g| {
            y = g;
            true
        }))
    }

    /// The way there, round what stands between.
    fn way(&self, from: Vec3, to: Vec2) -> Option<Vec<Vec2>> {
        if self.straight(from, to) {
            return Some(vec![to]);
        }
        let start = xz(from);
        let place = |c: (i32, i32)| start + Vec2::new(c.0 as f32, c.1 as f32) * CELL;
        let left = |c: (i32, i32)| (place(c).distance(to) * 100.0) as i32;
        let mut open = BinaryHeap::from([(Reverse(left((0, 0))), 0i32, (0, 0))]);
        // cell -> steps so far, height, where from
        let mut seen: HashMap<(i32, i32), (i32, f32, (i32, i32))> = HashMap::from([((0, 0), (0, from.y, (0, 0)))]);
        let mut looked = 0;
        while let Some((_, gone, c)) = open.pop() {
            let (best, y, _) = seen[&c];
            if gone > best {
                continue;
            }
            if place(c).distance(to) < CELL {
                let (mut line, mut c) = (vec![to], c);
                while c != (0, 0) {
                    line.push(place(c));
                    c = seen[&c].2;
                }
                line.reverse();
                return Some(self.pulled(from, line));
            }
            looked += 1;
            if looked > LOOKS {
                return None;
            }
            for (i, j) in [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)] {
                let n = (c.0 + i, c.1 + j);
                let gone = best + if i * j == 0 { 125 } else { 177 };
                if seen.get(&n).is_some_and(|s| s.0 <= gone) {
                    continue;
                }
                let Some(g) = self.next(place(n), y) else { continue };
                seen.insert(n, (gone, g, c));
                open.push((Reverse(gone + left(n)), gone, n));
            }
        }
        None
    }

    /// The same way without the corners it can do without.
    fn pulled(&self, from: Vec3, line: Vec<Vec2>) -> Vec<Vec2> {
        let mut out = Vec::new();
        let (mut at, mut k) = (from, 0);
        while k < line.len() {
            let far = (k..line.len().min(k + 9)).rev().find(|&j| self.straight(at, line[j])).unwrap_or(k);
            at = Vec3::new(line[far].x, self.ground(line[far], at.y), line[far].y);
            out.push(line[far]);
            k = far + 1;
        }
        out
    }
}

/// How far the ground lies over the water beside it (m): pools and rivers are drawn a little wider
/// than swimmers find them.
fn over_water(lay: &Layout, p: Vec2) -> f32 {
    static OVER: OnceLock<Vec<f32>> = OnceLock::new();
    let over = OVER.get_or_init(|| lay.over_water());
    let (nx, nz) = (lay.height.nx, lay.height.nz);
    let at = ((p + Vec2::new(EXT_X, EXT_Z)) / CELL_OF_LAND).clamp(Vec2::ZERO, Vec2::new((nx - 2) as f32, (nz - 2) as f32));
    let (i, j) = (at.x as usize, at.y as usize);
    [0, 1, nx, nx + 1].map(|k| over[j * nx + i + k]).into_iter().fold(f32::MAX, f32::min)
}

fn xz(p: Vec3) -> Vec2 {
    Vec2::new(p.x, p.z)
}

fn heading(way: Vec2) -> f32 {
    way.x.atan2(way.y)
}

/// How fast to turn (rad/s) from `yaw` to `to`.
fn turn(yaw: f32, to: f32, most: f32) -> f32 {
    let off = (to - yaw + PI).rem_euclid(TAU) - PI;
    (off * 3.0).clamp(-most, most)
}

fn feet<'a, 'w>(world: &'a IslandWorld<'w>, kind: usize) -> Feet<'a, 'w> {
    let hip = plan(kind).hip;
    Feet { world, wide: (0.34 * hip).max(0.12), climbs: (0.5 * hip).clamp(0.22, 0.45) }
}

/// Places of these kinds round a middle, where one of `kind` can stand, a walk apart.
fn places(world: &IslandWorld, kind: usize, middle: Vec2, round: f32, want: &[PlaceKind], dice: &mut Dice) -> Vec<(PlaceKind, Vec2)> {
    let lay = world.lay;
    let feet = feet(world, kind);
    let town = KINDS[kind].species == Species::Cat;
    let mut out: Vec<(PlaceKind, Vec2)> = Vec::new();
    for &what in want {
        let found = (0..160).find_map(|k| {
            let p = if what == PlaceKind::Waterhole && !town {
                // on a bank of the river or the lake
                let n = lay.river.len();
                let i = (dice.roll() * n as f32) as usize;
                let (a, b) = (*lay.river.get(i)?, *lay.river.get(i + 1)?);
                let side = Vec2::new(-(b - a).z, (b - a).x).normalize_or(Vec2::X) * if k % 2 == 0 { 1.0 } else { -1.0 };
                let edge = (0..24).map(|s| xz(a) + side * (0.5 * lay.river_width[i] + 0.25 * s as f32)).find(|q| lay.h(q.x, q.y) > a.y + 0.12)?;
                (edge.distance(middle) < 2.2 * round).then_some(edge + side * 0.25)?
            } else {
                middle + Vec2::from_angle(dice.roll() * TAU) * round * dice.roll().sqrt()
            };
            let m = lay.masks(p.x, p.y);
            let fits = match what {
                _ if town => m.road < 0.5,
                PlaceKind::Woods => m.forest > 0.35 && m.road < 0.1,
                PlaceKind::Meadow => m.forest < 0.5 && m.road < 0.1 && m.paved < 0.1,
                _ => m.road < 0.3,
            };
            let apart = if town { 5.0 } else { 14.0 };
            if !fits || lay.normal(p.x, p.y).y < 0.94 || out.iter().any(|o| o.1.distance(p) < apart) {
                return None;
            }
            // room for more than one
            let y = world.ground_below(Vec3::new(p.x, lay.ground(p.x, p.y) + 1.0, p.y));
            let open = (0..6).filter(|s| feet.next(p + Vec2::from_angle(*s as f32 * TAU / 6.0) * 0.8, y).is_some()).count();
            (feet.next(p, y).is_some() && open >= 4).then_some((what, p))
        });
        out.extend(found);
    }
    out
}

impl Beasts {
    /// The animals where this island has places for them. Their bodies grow in the background, if
    /// they are to be seen.
    #[must_use]
    pub fn new(world: &IslandWorld, bodies: bool) -> Self {
        use PlaceKind::{Meadow, Ridge, Waterhole, Woods};
        let start = std::time::Instant::now();
        let lay: &Layout = world.lay;
        let mut out = Self::default();
        if lay.river.is_empty() {
            return out;
        }
        if bodies {
            grow_all();
        }
        let river = |t: f32| xz(lay.river[((lay.river.len() - 1) as f32 * t) as usize]);
        let wild = [Waterhole, Meadow, Woods, Meadow, Woods, Ridge];
        let town = [Meadow, Waterhole, Woods, Meadow, Ridge, Woods, Meadow];
        let harbour = lay.harbor.boardwalk.get(lay.harbor.boardwalk.len() / 3).copied().unwrap_or(lay.harbor.plaza);
        let parts: [(&str, &[usize], Vec2, f32, &[PlaceKind]); 6] = [
            ("the river", &[DOE, DOE, BUCK, DOE], river(0.55), 60.0, &wild),
            ("the lake", &[DOE, DOE, DOE], xz(lay.lake_center), 95.0, &wild),
            ("the meadows", &[HARE, HARE, HARE, HARE], river(0.75), 45.0, &wild),
            ("the edge of the wood", &[FOX], river(0.35), 70.0, &wild),
            ("the harbour", &[CATS[0], CATS[1], CATS[2], CATS[3]], xz(harbour), 26.0, &town),
            ("the hill town", &[CATS[2], CATS[0], CATS[1]], xz(lay.town.plaza), 22.0, &town),
        ];
        for (n, (name, who, middle, round, want)) in parts.into_iter().enumerate() {
            let mut dice = Dice(7919 * (n as u32 + 3));
            let spots = places(world, who[0], middle, round, want, &mut dice);
            if spots.len() < 3 {
                crate::load_log::note(&format!("[animals] only {} places at {name}", spots.len()));
                continue;
            }
            let list: Vec<Spot> = spots.iter().map(|&(kind, pos)| Spot { kind, name, pos, size: 3.0 }).collect();
            let mut life = Life::empty(Land::country(name, &list), 0x5EED + n as u64);
            // nobody lives here who cannot be seen
            life.rules.closed = true;
            life.advance(8 * HOUR);
            let mut beasts: Vec<Beast> = Vec::new();
            for (i, &kind) in who.iter().enumerate() {
                let home = (i % list.len()) as u32;
                let id = life.animal(KINDS[kind].species, 0, home);
                let b = &mut life.beings[id as usize];
                (b.hunger, b.thirst) = (0.35 + 0.14 * (i % 4) as f32, 0.9 - 0.2 * (i % 4) as f32);
                let feet = feet(world, kind);
                let base = list[home as usize].pos;
                let y0 = world.ground_below(Vec3::new(base.x, lay.ground(base.x, base.y) + 1.0, base.y));
                let at = (0..24)
                    .map(|k| base + Vec2::from_angle(2.4 * k as f32 + i as f32) * 0.5 * (k as f32).sqrt())
                    .find(|p| beasts.iter().all(|b| xz(b.walker.at).distance(*p) > 1.2) && feet.straight(Vec3::new(base.x, y0, base.y), *p))
                    .unwrap_or(base);
                let at = Vec3::new(at.x, feet.ground(at, y0), at.y);
                let mut b = Beast {
                    kind,
                    id,
                    walker: templates()[kind].spawn(at, 1.9 * i as f32),
                    order: (Act::Idle, home),
                    way: Vec::new(),
                    doing: Doing::Standing,
                    since: 0.0,
                    calm: 60.0,
                    beat: (0.0, true),
                    dice: 977 * (i as u32 + 1) + n as u32,
                    seen: Default::default(),
                    at: [at; 2],
                };
                // onto its feet
                for _ in 0..30 {
                    b.walker.step(STEP, &Intent::STAND, |p| feet.ground(p, at.y));
                }
                b.keep();
                b.keep();
                beasts.push(b);
            }
            out.herds.push(Herd { life, beasts, due: 0.0 });
        }
        crate::load_log::note(&format!("[animals] {} walkers settled in {:?}", out.many(), start.elapsed()));
        out
    }

    #[must_use]
    pub fn many(&self) -> usize {
        self.herds.iter().map(|h| h.beasts.len()).sum()
    }

    /// On by [`STEP`]. `t` is the time of the game.
    pub fn step(&mut self, world: &IslandWorld, eye: Vec3, frights: &[Fright], t: f32) {
        self.time = t;
        crate::workers::each_mut(&mut self.herds, |_, h| {
            if h.beasts.iter().all(|b| b.walker.at.distance(eye) > AWAY) {
                return;
            }
            h.due += STEP * HASTE;
            if h.due > 12.0 {
                h.life.advance(h.due as _);
                h.due = h.due.fract();
            }
            h.fears(world, frights);
            for i in 0..h.beasts.len() {
                h.obey(world, i);
                h.walk(world, i, frights);
            }
        });
    }

    /// All that are in view from `eye`, at the time `t` of the game.
    #[must_use]
    pub fn draws(&self, eye: Vec3, t: f32) -> Vec<DynDraw> {
        let part = ((t - self.time) / STEP).clamp(0.0, 1.0);
        let all: Vec<&Beast> = self.herds.iter().flat_map(|h| &h.beasts).collect();
        let out = |b: &&Beast| {
            let at = b.at[0].lerp(b.at[1], part);
            let far = at.distance(eye);
            let hip = plan(b.kind).hip;
            if far > 320.0 * hip.max(0.25) {
                return None;
            }
            let dress = &BODIES[b.kind].get()?[usize::from(far > FURRY * hip.max(0.3)) + usize::from(far > FAR * hip.max(0.3))];
            let [was, now] = &b.seen;
            let joints: Vec<(Quat, Vec3)> = was.iter().zip(now).map(|(a, b)| (a.0.lerp(b.0, part), a.1.lerp(b.1, part))).collect();
            Some(bent(&dress.held, &dress.rest, &joints, at))
        };
        crate::workers::each(&all, out).into_iter().flatten().collect()
    }

    /// Where animal `n` is, which way it looks, and its hip height, for a picture of it.
    #[must_use]
    pub fn whereabouts(&self, n: usize) -> Option<(Vec3, f32, f32)> {
        let b = self.herds.iter().flat_map(|h| &h.beasts).nth(n)?;
        Some((b.walker.at, b.walker.yaw, plan(b.kind).hip))
    }
}

impl Herd {
    /// What Eris wants of it, and where.
    fn bound(&self, id: Id) -> (Act, u32) {
        let b = &self.life.beings[id as usize];
        b.trip.as_ref().map_or((b.act, b.at), |t| (t.plan.act, t.plan.place))
    }

    /// Whoever is frightened runs, and takes its own kind nearby along.
    fn fears(&mut self, world: &IslandWorld, frights: &[Fright]) {
        let from: Vec<(usize, Vec3, Vec3)> = self
            .beasts
            .iter()
            .filter(|b| b.doing != Doing::Fleeing)
            .filter_map(|b| {
                let shy = KINDS[b.kind].shy;
                let at = b.walker.at;
                // a fright reaches as far as it is loud, and those who are shy see it sooner
                let f = frights.iter().find(|(f, r)| f.distance(at) < if shy < 2.0 { shy.min(*r) } else { shy.max(*r) })?;
                Some((b.kind, at, f.0))
            })
            .collect();
        for i in 0..self.beasts.len() {
            let b = &self.beasts[i];
            if b.doing == Doing::Fleeing {
                continue;
            }
            let (shy, at) = (KINDS[b.kind].shy, b.walker.at);
            let hit = from.iter().find(|(k, there, _)| there.distance(at) < 0.01 || shy > 2.0 && KINDS[*k].species == KINDS[b.kind].species && there.distance(at) < 14.0);
            if let Some(&(_, _, f)) = hit {
                self.life.scare(b.id);
                self.bolt(world, i, f);
            }
        }
    }

    /// Off to where it is safe: not past whoever frightened it.
    fn bolt(&mut self, world: &IslandWorld, i: usize, from: Vec3) {
        let b = &self.beasts[i];
        let (at, kind) = (b.walker.at, b.kind);
        let away = (xz(at) - xz(from)).normalize_or(Vec2::X);
        let feet = feet(world, kind);
        let far = if KINDS[kind].shy < 2.0 { 5.0 } else { 26.0 };
        let mut goals: Vec<Vec2> = [0.0f32, 0.5, -0.5, 1.0, -1.0, 1.5, -1.5].iter().map(|a| xz(at) + Vec2::from_angle(*a).rotate(away) * far).collect();
        goals.extend([0.0f32, 0.8, -0.8, 1.6, -1.6].iter().map(|a| xz(at) + Vec2::from_angle(*a).rotate(away) * far * 0.35));
        let to = goals.into_iter().find(|g| feet.straight(at, *g));
        let order = self.bound(b.id);
        let b = &mut self.beasts[i];
        b.way = to.into_iter().collect();
        (b.order, b.doing, b.since, b.calm) = (order, Doing::Fleeing, 0.0, 0.0);
    }

    /// Takes a new order from Eris once the last thing is done.
    fn obey(&mut self, world: &IslandWorld, i: usize) {
        let b = &self.beasts[i];
        let order = self.bound(b.id);
        let busy = match b.doing {
            Doing::Going => true,
            Doing::Fleeing => !b.way.is_empty() || b.since < 1.5,
            Doing::Standing => b.since < 3.0,
            _ => b.since < 22.0,
        };
        if busy || order == b.order && !matches!(b.doing, Doing::Fleeing | Doing::Standing) {
            return;
        }
        let at = b.walker.at;
        let place = &self.life.land.places[order.1 as usize];
        if order.1 != b.order.1 || xz(at).distance(place.pos) > 9.0 {
            // a spot of its own there
            let feet = feet(world, b.kind);
            let y = world.lay.ground(place.pos.x, place.pos.y) + 0.4;
            let taken = |p: Vec2| self.beasts.iter().enumerate().any(|(k, o)| k != i && o.way.last().copied().unwrap_or(xz(o.walker.at)).distance(p) < 1.3);
            let to = (0..14).map(|k| place.pos + Vec2::from_angle(2.4 * k as f32 + i as f32) * 0.55 * (k as f32).sqrt()).find(|p| !taken(*p) && feet.next(*p, feet.ground(*p, y)).is_some());
            let way = to.and_then(|to| feet.way(at, to));
            let b = &mut self.beasts[i];
            b.order = order;
            match way {
                Some(way) => (b.doing, b.since, b.way) = (Doing::Going, 0.0, way),
                // no way there: it stays, and does here what it wanted to do there
                None => (b.doing, b.since) = (Doing::Resting, 0.0),
            }
            return;
        }
        let b = &mut self.beasts[i];
        let doing = match order.0 {
            Act::Drink => Doing::Drinking,
            Act::Graze | Act::Forage | Act::Nose => Doing::Grazing,
            Act::Rest | Act::Sleep if b.calm > 14.0 => Doing::Resting,
            // whoever has seen people all its life lies down in front of them
            Act::Roam | Act::Idle if KINDS[b.kind].species == Species::Cat && b.calm > 14.0 && b.dice % 3 != 0 => Doing::Resting,
            _ => Doing::Standing,
        };
        if doing != b.doing || order != b.order {
            (b.doing, b.since, b.beat) = (doing, 0.0, (0.0, true));
        }
        b.order = order;
    }

    fn walk(&mut self, world: &IslandWorld, i: usize, frights: &[Fright]) {
        let others: Vec<Vec2> = self.beasts.iter().enumerate().filter(|(k, _)| *k != i).map(|(_, o)| xz(o.walker.at)).collect();
        let b = &mut self.beasts[i];
        let kind = &KINDS[b.kind];
        let feet = feet(world, b.kind);
        let hip = plan(b.kind).hip;
        b.since += STEP;
        b.calm += STEP;
        let place = b.walker.at;
        let (at, yaw) = (xz(place), b.walker.yaw);
        let ahead = Vec2::new(yaw.sin(), yaw.cos());
        let runs = b.doing == Doing::Fleeing;
        let mut want = Intent::STAND;
        want.alarm = (1.0 - (b.calm - 4.0) / 9.0).clamp(0.0, 1.0);
        while b.way.first().is_some_and(|w| w.distance(at) < if runs { 0.5 + 0.9 * hip } else { 0.15 + 0.35 * hip }) {
            b.way.remove(0);
        }
        if let Some(&next) = b.way.first() {
            let mut to = next - at;
            // round each other, not through
            for o in &others {
                let off = at - *o;
                if off.length() < 1.7 * hip.max(0.4) && off.dot(ahead) < 0.2 {
                    to += off.perp().normalize_or_zero() * 0.8 + off * 0.4;
                }
            }
            let to = heading(to);
            want.turn = turn(yaw, to, if runs { 3.4 } else { 1.7 });
            let on = (to - yaw).cos().max(0.0);
            let far = at.distance(next) + b.way.windows(2).map(|w| w[0].distance(w[1])).sum::<f32>();
            want.speed = if runs { kind.run.min(0.8 + (5.2 * far).sqrt()) * on } else { kind.walk.min(0.2 + far) * on * on };
            // stuck somewhere: it thinks again
            if b.since > 6.0 + 2.5 * far / kind.walk + 30.0 {
                b.way.clear();
            }
        } else {
            if b.doing == Doing::Going || runs && b.since > 1.0 {
                (b.doing, b.since) = (Doing::Standing, if runs { 0.0 } else { 3.0 });
            }
            if b.since >= b.beat.0 {
                let down = !b.beat.1;
                let mut dice = Dice(b.dice);
                let long = if down { 6.0 + 9.0 * dice.roll() } else { 1.8 + 2.8 * dice.roll() };
                b.beat = (b.since + long, down);
                // a few steps on to the next mouthful
                if down && b.doing == Doing::Grazing {
                    let to = at + (Vec2::from_angle(dice.roll() * TAU) * 0.6 + ahead * 0.9) * hip.max(0.3);
                    if feet.straight(place, to) && others.iter().all(|o| o.distance(to) > 1.6 * hip) {
                        b.way.push(to);
                    }
                }
                b.dice = dice.0;
            }
            if matches!(b.doing, Doing::Grazing | Doing::Drinking) && b.beat.1 {
                want.head = if b.doing == Doing::Grazing && kind.species != Species::Cat && kind.species != Species::Fox { Head::Graze } else { Head::Ground };
            }
        }
        // it stops what it does and watches who comes
        let near = frights.iter().filter(|f| f.1 < 20.0).map(|f| f.0).filter(|f| f.distance(place) < kind.shy * 1.4 + 4.0).min_by(|a, b| a.distance(place).total_cmp(&b.distance(place)));
        if let Some(p) = near.filter(|_| !runs) {
            if (b.since + 1.7 * i as f32).rem_euclid(13.0) < 7.5 {
                want.head = Head::Look(p + Vec3::Y * 0.4);
                if kind.shy > 2.0 {
                    want.alarm = want.alarm.max(0.4);
                    want.speed *= 0.3;
                }
            }
        }
        // hares rest as they sit
        b.walker.rest(b.doing == Doing::Resting && kind.species != Species::Rabbit);
        b.walker.step(STEP, &want, |p| feet.ground(p, place.y));
        b.keep();
    }
}

impl Beast {
    /// Keeps the step it has just made, to be drawn.
    fn keep(&mut self) {
        let at = self.walker.at;
        let joints = self.walker.pose().joints;
        self.seen.swap(0, 1);
        self.seen[1] = joints;
        self.at = [self.at[1], at];
        if self.seen[0].len() != self.seen[1].len() || self.at[0].distance(at) > PUT {
            self.seen[0] = self.seen[1].clone();
            self.at[0] = at;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::play::world::test_layout;

    #[test]
    fn cached_animals_appear_before_any_missing_kind_grows() {
        let slots: [OnceLock<usize>; 4] = std::array::from_fn(|_| OnceLock::new());
        let (mut read, mut grown) = (Vec::new(), Vec::new());
        stream_bodies(
            &slots,
            |k| {
                read.push(k);
                if k == 2 {
                    assert_eq!(slots[1].get(), Some(&101), "publish each hit immediately");
                }
                [None, Some(101), None, Some(103)][k]
            },
            |k| {
                assert_eq!(slots[1].get(), Some(&101));
                assert_eq!(slots[3].get(), Some(&103));
                grown.push(k);
                200 + k
            },
        );
        assert_eq!(read, [0, 1, 2, 3]);
        assert_eq!(grown, [0, 2]);
        stream_bodies(&slots, |_| panic!("already loaded"), |_| panic!("already grown"));
        assert_eq!(slots.map(|slot| slot.into_inner().unwrap()), [200, 101, 202, 103]);
    }

    #[test]
    fn a_body_comes_back_from_its_file() {
        for locks in [0, 80] {
            let all = grow_dresses(plan(HARE), 0.03, locks);
            let bytes = pack(&all);
            let back = unpack(&bytes).expect("whole");
            assert_eq!(Arc::ptr_eq(&all[0], &all[1]), locks == 0);
            assert_eq!(Arc::ptr_eq(&back[0], &back[1]), locks == 0);
            assert_eq!(bytes, pack(&back));
            for (fresh, restored) in all.iter().zip(&back) {
                assert_eq!(fresh.held.bones, restored.held.bones);
                assert_eq!(fresh.rest, restored.rest);
                assert_eq!(fresh.held.mesh.indices, restored.held.mesh.indices);
                assert_eq!(bytemuck::cast_slice::<_, u8>(&fresh.held.mesh.vertices), bytemuck::cast_slice::<_, u8>(&restored.held.mesh.vertices));
            }
            assert!(unpack(&bytes[..bytes.len() - 5]).is_none());
            let mut trailing = bytes;
            trailing.push(0);
            assert!(unpack(&trailing).is_none());
        }
    }

    #[test]
    fn animal_cook_key_tracks_the_exact_plan_and_requested_detail() {
        let mut p = plan(HARE).clone();
        let base = body_key(&p, 0.03, 0);
        assert_eq!(base, body_key(plan(HARE), 0.03, 0));
        assert_ne!(base, body_key(&p, 0.03, 1));
        assert_ne!(base, body_key(&p, 0.02, 0));
        p.skin.seed ^= 1;
        assert_ne!(base, body_key(&p, 0.03, 0));
        p.skin.seed ^= 1;
        p.bones[0].head.x += 0.01;
        assert_ne!(base, body_key(&p, 0.03, 0));
    }

    #[test]
    fn animals_live_on_the_island_and_make_way() {
        let lay = test_layout();
        let world = IslandWorld::new(lay);
        let mut all = Beasts::new(&world, false);
        assert!(all.many() >= 16, "{} animals", all.many());
        let mut did: HashMap<(usize, String), u32> = HashMap::new();
        let start: Vec<Vec3> = all.herds.iter().flat_map(|h| &h.beasts).map(|b| b.walker.at).collect();
        let mut gone = vec![0.0f32; start.len()];
        for h in 0..all.herds.len() {
            let eye = all.herds[h].beasts[0].walker.at;
            let one = std::time::Instant::now();
            for k in 0..60 * 90 {
                all.step(&world, eye, &[], k as f32 * STEP);
                for b in &all.herds[h].beasts {
                    *did.entry((h, format!("{:?}", b.doing))).or_default() += 1;
                }
            }
            println!("herd {h}: {:?} a step", one.elapsed() / (60 * 90));
        }
        for (k, b) in all.herds.iter().flat_map(|h| &h.beasts).enumerate() {
            gone[k] = b.walker.at.distance(start[k]);
            let (p, hip) = (b.walker.at, plan(b.kind).hip);
            assert!(p.is_finite() && (p.y - world.ground_below(p + Vec3::Y * 0.6)).abs() < 0.3 * hip + 0.1, "{k} at {p}, ground {}", world.ground_below(p + Vec3::Y * 0.6));
            assert!(!world.blocked(p + Vec3::Y * 0.1, 0.02), "{k} stands in something at {p}");
        }
        let mut did: Vec<_> = did.into_iter().collect();
        did.sort();
        println!("{did:?}\nwent {gone:.1?}");
        assert!(gone.iter().filter(|g| **g > 1.0).count() * 2 > gone.len(), "most of them went somewhere");
        // a deer runs from somebody, a cat only makes way
        for (h, far) in [(0, 9.0), (4, 1.5)] {
            let (at, yaw) = (all.herds[h].beasts[0].walker.at, all.herds[h].beasts[0].walker.yaw);
            let who = at + Vec3::new(yaw.sin(), 0.0, yaw.cos()) * if h == 0 { 6.0 } else { 0.8 };
            for k in 0..60 * 5 {
                all.step(&world, at, &[(who, 4.0)], 1000.0 + k as f32 * STEP);
            }
            let now = all.herds[h].beasts[0].walker.at.distance(who);
            println!("herd {h}: {now:.1} m away from who frightened it");
            assert!(now > far, "herd {h}: {now}");
        }
    }
}
