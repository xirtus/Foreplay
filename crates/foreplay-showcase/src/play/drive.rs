//! Drivable cars on the island: `foreplay_gameplay::Vehicle` rigs turned
//! into island meshes ([`DynDraw`]s with the scene's material ids), parked
//! on the town ring, at the harbour and on the coast road.
//!
//! The rig owns physics, damage and its renderer-free part meshes; this
//! module only spawns, steps (with car-to-car contacts), converts meshes
//! (cached per part mesh, so a car costs nothing to redraw until it is
//! dented) and hands out the chase camera.
//!
//! With the SupraSurfer models present ([`crate::play::asset_root`]) the
//! island gets Andreas's own cars instead: [`fit`] fits the rig to each GLB,
//! [`skin`] draws the imported body (crushed, panels detaching, glass
//! cracking and shattering into [`GlassShard`]s) on the live rig.
//!
//! [`parts`] brings the cars that are made of all their real parts.

pub mod fit;
pub mod glb;
mod meshopt;
pub mod airbag;
pub mod cracks;
pub mod parts;
pub mod react;
pub mod skin;
pub mod stains;

use super::{DynDraw, TexturedDraw};
use fit::CarModel;
use skin::CarSkin;
use crate::layout::{Layout, RoadKind};
use crate::mesh::{mat, Mesh, Vertex};
use bevy_math::{Quat, Vec2, Vec3};
use foreplay_gameplay::vehicle::{collide_cars, ChaseCamera, PartMesh, RenderMaterial};
use foreplay_gameplay::{Vehicle, VehicleArchetype, VehicleEvent, VehicleInput, WorldQuery};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// How close (m) the player must stand to a car's door to get in.
pub const ENTER_RANGE: f32 = 3.2;

/// Body colours of the parked cars (linear RGB), distinct at a glance.
const LIVERIES: [[f32; 4]; 4] = [
    [0.55, 0.015, 0.012, 1.0], // signal red
    [0.01, 0.09, 0.42, 1.0],   // deep blue
    [0.75, 0.55, 0.04, 1.0],   // saffron
    [0.03, 0.22, 0.11, 1.0],   // racing green
];

fn island_mat(m: RenderMaterial) -> u32 {
    match m {
        RenderMaterial::Paint => mat::GLOSS_PAINT,
        RenderMaterial::Trim | RenderMaterial::Chrome => mat::METAL,
        RenderMaterial::Glass | RenderMaterial::GlassCracked => mat::GLASS_DARK,
        RenderMaterial::Rubber | RenderMaterial::Interior => mat::FABRIC,
        RenderMaterial::Lamp => mat::EMISSIVE,
    }
}

/// Convert one rig part mesh into an island mesh with a flat paint.
#[must_use]
pub fn part_to_mesh(pm: &PartMesh, material: RenderMaterial, color: [f32; 4]) -> Mesh {
    let m = island_mat(material);
    // cracked glass: milky, lighter; chrome: bright; trim: as given
    let color = match material {
        RenderMaterial::GlassCracked => [color[0] * 0.6 + 0.35, color[1] * 0.6 + 0.37, color[2] * 0.6 + 0.4, color[3]],
        _ => color,
    };
    let aux = match material {
        RenderMaterial::Chrome => 1.0, // polished
        RenderMaterial::GlassCracked => 0.6,
        _ => 0.0,
    };
    let vertices = pm
        .positions
        .iter()
        .zip(&pm.normals)
        .map(|(p, n)| Vertex { pos: *p, normal: *n, uv: [p[0] + p[1], p[2] + p[1]], color, mat: m, aux, wind: 0.0, ao: 1.0 })
        .collect();
    Mesh { vertices, indices: pm.indices.clone() }
}

type CacheKey = (usize, u8, [u32; 4]);

/// The island's cars.
pub struct Garage {
    pub cars: Vec<Vehicle>,
    /// Body colour per car (overrides the archetype's paint).
    pub liveries: Vec<[f32; 4]>,
    /// Converted meshes, keyed by part mesh identity + material + colour.
    /// Holds the rig's `Arc` so a key's address cannot be reused.
    cache: Mutex<HashMap<CacheKey, (Arc<PartMesh>, Arc<Mesh>)>>,
    /// Imported body per car (`None` = procedural rig body).
    skins: Mutex<Vec<Option<CarSkin>>>,
    /// Meshes of the cars made of parts, by car index.
    parts: Mutex<HashMap<usize, parts::PartsSkin>>,
    /// Lighter ones of those for looking at from further off.
    afar: parts::Shelf,
    /// Such cars that are still being worked out.
    coming: Option<parts::Coming>,
    /// Shattered glass tumbling on the ground.
    pub shards: Vec<GlassShard>,
    held: u32,
    /// How long each car has stood still, and how it stood then.
    rests: Vec<Rest>,
    ticks: u32,
    /// AI drivers' inputs by car index (`traffic.rs`); the other cars the
    /// player is not in stay parked.
    pub autopilot: HashMap<usize, VehicleInput>,
    /// The cars here are to meet head on in traffic: how fast (km/h), and see `Traffic::head_on`.
    pub head_on: Option<(f32, f32)>,
}

/// One piece of shattered glass, or a crumb of lamp, trim or paint.
#[derive(Clone, Copy, Debug)]
pub struct GlassShard {
    pub pos: Vec3,
    pub vel: Vec3,
    pub axis: Vec3,
    pub angle: f32,
    pub spin: f32,
    pub size: f32,
    pub age: f32,
    /// Material and colour.
    pub look: (u32, [f32; 4]),
}

/// A broken bit as a solid: a crooked plate, five corners round it above and below, no two alike.
/// Glass crumbles into stubby dice, the rest breaks in thinner chips.
fn chip(s: &GlassShard) -> impl Iterator<Item = [Vec3; 3]> + use<> {
    const N: usize = 5;
    // the corners come from the axis it tumbles about, which every bit has its own of
    let h = |k: usize| (s.axis.x * (12.9 + k as f32) + s.axis.y * (78.2 - 3.0 * k as f32) + s.axis.z * 37.7).sin();
    let thick = s.size * if s.look.0 == mat::GLASS_DARK { 0.38 } else { 0.18 };
    let ring: [[Vec3; 2]; N] = std::array::from_fn(|k| {
        let (sin, cos) = ((k as f32 + 0.35 * h(k)) / N as f32 * std::f32::consts::TAU).sin_cos();
        let r = s.size * (0.72 + 0.28 * h(k + N));
        // bent over a little, as torn trim is
        let lift = 0.25 * r * cos * h(2 * N);
        [1.0, -1.0].map(|up| Vec3::new(r * cos * (1.0 - 0.08 * up), thick * up + lift, r * 0.75 * sin))
    });
    (0..N).flat_map(move |k| {
        let ([a, b], [c, d]) = (ring[k], ring[(k + 1) % N]);
        let [top, low] = ring[0];
        // the two sides at the first corner need no more
        let caps = if k == 0 || k == N - 1 { 2 } else { 4 };
        [[a, c, d], [a, d, b], [top, c, a], [low, b, d]].into_iter().take(caps)
    })
}

/// Metres from the player within which a crash is followed as finely as can be.
const CLOSE: f32 = 50.0;
const SHARD_LIFE: f32 = 9.0;
const MAX_SHARDS: usize = 900;
const GLASS: (u32, [f32; 4]) = (mat::GLASS_DARK, [0.55, 0.62, 0.66, 0.6]);
/// What a crash breaks off in crumbs: black trim, lamp glass, amber and red lenses, bare metal.
const CRUMBS: [(u32, [f32; 4]); 6] = [
    (mat::GLOSS_PAINT, [0.02, 0.02, 0.022, 1.0]),
    (mat::GLOSS_PAINT, [0.03, 0.03, 0.03, 1.0]),
    GLASS,
    (mat::GLOSS_PAINT, [0.85, 0.32, 0.03, 1.0]),
    (mat::GLOSS_PAINT, [0.5, 0.015, 0.01, 1.0]),
    (mat::METAL, [0.55, 0.56, 0.58, 1.0]),
];

impl std::fmt::Debug for Garage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Garage").field("cars", &self.cars.len()).finish()
    }
}

/// A road-side parking spot: point `k` of `pts`, facing along the road,
/// shifted onto the right-hand lane.
fn spot_on(pts: &[Vec3], k: usize, lane: f32) -> (Vec3, f32) {
    let n = pts.len();
    let a = pts[k % n];
    let b = pts[(k + 1) % n];
    let f = Vec2::new(b.x - a.x, b.z - a.z).normalize_or(Vec2::Y);
    let right = Vec2::new(-f.y, f.x);
    let p = Vec2::new(a.x, a.z) + right * lane;
    (Vec3::new(p.x, a.y, p.y), f.x.atan2(f.y))
}

/// A car nobody uses, that stands.
#[derive(Clone, Copy, Debug, Default)]
struct Rest {
    /// Ticks without a move.
    quiet: u32,
    /// As its last tick left it.
    seen: Option<(Vec3, Quat, Vec3, Vec3, f32)>,
}

impl Rest {
    fn state(c: &Vehicle) -> (Vec3, Quat, Vec3, Vec3, f32) {
        (c.pos, c.rot, c.vel, c.ang, c.engine_health)
    }

    /// Whether `car` has stood long enough to be left alone. Whatever pushes, hits or moves it
    /// wakes it.
    fn still(&mut self, car: &Vehicle, used: bool) -> bool {
        let calm = !used
            && self.seen == Some(Self::state(car))
            && car.vel.length_squared() < 0.05 * 0.05
            && car.ang.length_squared() < 0.05 * 0.05
            && !car.burning
            && car.engine_health >= 650.0
            && car.submerged <= 0.0
            && car.debris.is_empty()
            && car.winch.is_none();
        self.quiet = if calm { self.quiet + 1 } else { 0 };
        self.quiet > 120
    }
}

impl Garage {
    /// An empty garage (add cars with [`Garage::push`]).
    #[must_use]
    pub fn new() -> Self {
        Self { cars: Vec::new(), liveries: Vec::new(), cache: Mutex::new(HashMap::new()), skins: Mutex::new(Vec::new()), parts: Mutex::default(), afar: parts::Shelf::default(), coming: None, shards: Vec::new(), held: 0, rests: Vec::new(), ticks: 0, autopilot: HashMap::new(), head_on: None }
    }

    pub fn push(&mut self, car: Vehicle, livery: [f32; 4]) -> usize {
        self.cars.push(car);
        self.liveries.push(livery);
        self.skins_mut().push(None);
        self.cars.len() - 1
    }

    fn skins_mut(&mut self) -> &mut Vec<Option<CarSkin>> {
        self.skins.get_mut().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Park an imported car: the rig fitted to `model` at `at`, facing `yaw`.
    pub fn push_model(&mut self, model: Arc<CarModel>, at: Vec3, yaw: f32, world: &dyn WorldQuery) -> usize {
        let mut car = Vehicle::with_spec(model.archetype, model.spec, at, yaw, world);
        car.set_part_boxes(model.part_boxes);
        let i = self.push(car, [1.0; 4]);
        self.skins_mut()[i] = Some(CarSkin::new(model));
        i
    }

    /// The imported model of car `i`, if it has one.
    #[must_use]
    pub fn model(&self, i: usize) -> Option<Arc<CarModel>> {
        self.skins.lock().unwrap_or_else(std::sync::PoisonError::into_inner).get(i).and_then(|s| s.as_ref().map(|s| s.model.clone()))
    }

    /// Andreas's cars on the island's open roads: the coast road shoulder,
    /// the harbour road, the beach lot by the surf beach, the lake lane and
    /// the falls road; the rock crawler at the foot of the cliff trail. The
    /// town ring is too tight for parked cars. `None` when a model is missing
    /// or fails to fit (the caller falls back to the procedural cars).
    #[must_use]
    pub fn spawn_imported(lay: &Layout, world: &dyn WorldQuery, root: &std::path::Path) -> Option<Self> {
        let mut models: Vec<Arc<CarModel>> = Vec::new();
        for def in fit::CARS {
            match fit::load_car(root, def) {
                Ok(m) => models.push(m),
                Err(e) => eprintln!("suprasurfer car {}: {e}", def.id),
            }
        }
        if models.len() < 4 {
            return None;
        }
        let mut g = Self::new();
        let mut taken: Vec<Vec3> = Vec::new();
        let free = |p: Vec3, half: f32, taken: &[Vec3]| {
            let y = world.height(p.x, p.z);
            !world.blocked(Vec3::new(p.x, y, p.z), 1.6)
                && !world.blocked(Vec3::new(p.x, y, p.z) + Vec3::X * half, 1.2)
                && !world.blocked(Vec3::new(p.x, y, p.z) - Vec3::X * half, 1.2)
                && !world.blocked(Vec3::new(p.x, y, p.z) + Vec3::Z * half, 1.2)
                && !world.blocked(Vec3::new(p.x, y, p.z) - Vec3::Z * half, 1.2)
                && taken.iter().all(|q| q.distance(p) > 9.0)
                && y > 0.6
                && world.normal(p.x, p.z).y > 0.94
                && [Vec3::X, Vec3::NEG_X, Vec3::Z, Vec3::NEG_Z].iter().all(|d| (world.height(p.x + d.x * half, p.z + d.z * half) - y).abs() < 0.3 * half.max(1.0))
                // not straddling a raised road edge (the floor follows the drawn ribbon)
                && [Vec3::X, Vec3::NEG_X, Vec3::Z, Vec3::NEG_Z].iter().all(|d| (world.height(p.x + d.x * 1.2, p.z + d.z * 1.2) - y).abs() < 0.12)
        };
        // try spots k = start, start + step, ... along `pts`
        let place = |g: &mut Self, m: &Arc<CarModel>, pts: &[Vec3], start: usize, lane: f32, taken: &mut Vec<Vec3>| -> bool {
            if pts.len() < 2 {
                return false;
            }
            // on the road's edge, clear of the centre line
            let lane = lane.min(m.spec.half_extents[0] + 0.4).max(lane - m.spec.half_extents[0] - 0.3);
            for k in 0..pts.len() {
                let (p, yaw) = spot_on(pts, start + k, lane);
                if free(p, m.spec.half_extents[2], taken) {
                    g.push_model(m.clone(), p, yaw, world);
                    taken.push(p);
                    return true;
                }
            }
            false
        };
        let by_id = |id: &str| models.iter().find(|m| m.def.id == id).cloned();
        let asphalt: Vec<&crate::layout::Road> = lay.roads.iter().filter(|r| matches!(r.kind, RoadKind::Asphalt)).collect();
        let lanes: Vec<&crate::layout::Road> = lay.roads.iter().filter(|r| matches!(r.kind, RoadKind::Lane)).collect();
        let nearest = |roads: &[&crate::layout::Road], target: Vec3| -> Option<(Vec<Vec3>, usize)> {
            roads
                .iter()
                .flat_map(|r| r.pts.iter().enumerate().map(move |(k, p)| (*r, k, Vec2::new(p.x - target.x, p.z - target.z).length())))
                .min_by(|a, b| a.2.total_cmp(&b.2))
                .map(|(r, k, _)| (r.pts.clone(), k))
        };
        let mut placed: Vec<&str> = Vec::new();
        // the rock crawler at the foot of the cliff trail (the cobbled stair-lane)
        if let (Some(m), Some(trail)) = (by_id("rock-crawler"), lay.roads.iter().find(|r| matches!(r.kind, RoadKind::Dirt) && (r.width - 3.2).abs() < 0.01)) {
            if let Some(end) = trail.pts.last() {
                if let Some((pts, k)) = nearest(&asphalt, *end) {
                    if place(&mut g, &m, &pts, k, 6.0, &mut taken) {
                        placed.push("rock-crawler");
                    }
                }
            }
        }
        // beach lot: the coast road nearest the surf beach
        for (id, lane, skip) in [("vw-bus", 6.2, 0usize), ("jeep-wrangler", 6.0, 3)] {
            if let (Some(m), Some((pts, k))) = (by_id(id), nearest(&asphalt, lay.surf_beach)) {
                if place(&mut g, &m, &pts, k + skip, lane, &mut taken) {
                    placed.push(id);
                }
            }
        }
        // harbour: the harbour road, from the plaza end
        for (id, back) in [("crownvic", 2usize), ("custom-van", 6)] {
            if let (Some(m), Some((pts, k))) = (by_id(id), nearest(&lanes, lay.harbor.plaza)) {
                let start = k.saturating_sub(back);
                if place(&mut g, &m, &pts, start, 4.6, &mut taken) {
                    placed.push(id);
                }
            }
        }
        // lookout road: the lake lane towards the lookout trail
        for (id, off) in [("land-cruiser", 0usize), ("toyota-4runner", 4)] {
            if let (Some(m), Some((pts, k))) = (by_id(id), nearest(&lanes, lay.lookout)) {
                if place(&mut g, &m, &pts, k + off, 4.6, &mut taken) {
                    placed.push(id);
                }
            }
        }
        // the rest along the coast road shoulder, spread out
        if let Some(ring) = asphalt.iter().max_by_key(|r| r.pts.len()) {
            let rest: Vec<Arc<CarModel>> = models.iter().filter(|m| !placed.contains(&m.def.id)).cloned().collect();
            let n = ring.pts.len();
            let hp = lay.harbor.plaza;
            let k0 = ring.pts.iter().enumerate().min_by(|a, b| a.1.distance(hp).total_cmp(&b.1.distance(hp))).map_or(0, |(k, _)| k);
            for (j, m) in rest.iter().enumerate() {
                // first one close to the harbour (the "car" spawn), then spread round the island
                let start = k0 + j * n / rest.len().max(1);
                place(&mut g, m, &ring.pts, start, 6.0, &mut taken);
            }
        }
        (g.cars.len() >= 4).then_some(g)
    }

    /// Park four cars: two on the town ring road, one at the harbour, one
    /// on the coast road. Spots that a building or prop blocks are skipped.
    #[must_use]
    pub fn spawn_island(lay: &Layout, world: &dyn WorldQuery) -> Self {
        if let Some(g) = crate::play::asset_root().and_then(|root| Self::spawn_imported(lay, world, &root)) {
            return g;
        }
        Self::spawn_procedural(lay, world)
    }

    /// The four procedural rig cars (no model folder).
    #[must_use]
    pub fn spawn_procedural(lay: &Layout, world: &dyn WorldQuery) -> Self {
        let mut g = Self::new();
        let free = |p: Vec3, taken: &[Vec3]| !world.blocked(Vec3::new(p.x, world.height(p.x, p.z), p.z), 1.6) && taken.iter().all(|q| q.distance(p) > 12.0);
        let mut taken: Vec<Vec3> = Vec::new();
        let place = |g: &mut Self, pts: &[Vec3], start: usize, arch: VehicleArchetype, lane: f32, taken: &mut Vec<Vec3>| {
            if pts.len() < 2 {
                return;
            }
            for k in 0..pts.len() {
                let (p, yaw) = spot_on(pts, start + k, lane);
                if free(p, taken) {
                    let car = Vehicle::new(arch, p, yaw, world);
                    let livery = LIVERIES[g.cars.len() % LIVERIES.len()];
                    g.push(car, livery);
                    taken.push(p);
                    return;
                }
            }
        };
        // town ring: the outer ring road
        if let Some(ring) = lay.town.rings.last() {
            place(&mut g, ring, 0, VehicleArchetype::ApexGT, 1.6, &mut taken);
            place(&mut g, ring, ring.len() / 2, VehicleArchetype::VanguardMuscle, 1.6, &mut taken);
        }
        // harbour: the asphalt road point nearest the harbour plaza
        let asphalt: Vec<&crate::layout::Road> = lay.roads.iter().filter(|r| matches!(r.kind, RoadKind::Asphalt)).collect();
        let hp = lay.harbor.plaza;
        if let Some((road, k)) = asphalt
            .iter()
            .flat_map(|r| r.pts.iter().enumerate().map(move |(k, p)| (*r, k, p.distance(hp))))
            .min_by(|a, b| a.2.total_cmp(&b.2))
            .map(|(r, k, _)| (r, k))
        {
            place(&mut g, &road.pts, k, VehicleArchetype::Outlander4x4, 1.8, &mut taken);
        }
        // coast road: the longest asphalt road, a third of the way along
        if let Some(road) = asphalt.iter().max_by_key(|r| r.pts.len()) {
            place(&mut g, &road.pts, road.pts.len() / 3, VehicleArchetype::ApexGT, 1.8, &mut taken);
        }
        g
    }

    /// Line every car up side by side across a straight, flat stretch of the
    /// coast road (a showroom for captures). Returns where to stand to see
    /// them (feet) and the direction to face.
    pub fn line_up(&mut self, lay: &Layout, world: &dyn WorldQuery) -> Option<(Vec3, Vec3)> {
        let ring = lay.roads.iter().filter(|r| matches!(r.kind, RoadKind::Asphalt)).max_by_key(|r| r.pts.len())?;
        let pts = &ring.pts;
        let n = pts.len();
        let span = self.cars.len() as f32 * 3.6 + 8.0;
        let steps = (span / 6.0).ceil() as usize + 1;
        let straight = (0..n).filter_map(|k| {
            let a = pts[k];
            let b = pts[(k + steps) % n];
            let d = Vec2::new(b.x - a.x, b.z - a.z);
            let len: f32 = (0..steps).map(|j| pts[(k + j) % n].distance(pts[(k + j + 1) % n])).sum();
            let flat = (0..steps).all(|j| (pts[(k + j) % n].y - a.y).abs() < 1.5);
            let side = Vec2::new(-d.y, d.x).normalize_or_zero();
            let clear = (0..=steps).all(|j| {
                let p = pts[(k + j) % n];
                (-6..=14).all(|o| !world.blocked(Vec3::new(p.x + side.x * o as f32, p.y, p.z + side.y * o as f32), 1.0))
            });
            (flat && clear && d.length() > len * 0.97 && a.y > 1.0).then_some((k, a.y))
        });
        let (k, _) = straight.min_by(|a, b| a.1.total_cmp(&b.1))?;
        let a = pts[k];
        let b = pts[(k + steps) % n];
        let f = Vec3::new(b.x - a.x, 0.0, b.z - a.z).normalize();
        let side = Vec3::new(-f.z, 0.0, f.x);
        let yaw = side.x.atan2(side.z);
        let count = self.cars.len();
        for i in 0..count {
            let p = a + f * (4.0 + i as f32 * 3.6);
            if let Some(s) = self.cars[i].shell() {
                self.cars[i] = Vehicle::from_parts(s.pattern().clone(), p, yaw, world);
                continue;
            }
            let fresh = Vehicle::with_spec(self.cars[i].archetype, self.cars[i].spec, p, yaw, world);
            self.cars[i].pos = fresh.pos;
            self.cars[i].rot = fresh.rot;
            self.cars[i].vel = Vec3::ZERO;
            self.cars[i].ang = Vec3::ZERO;
            for (w, fw) in self.cars[i].wheels.iter_mut().zip(fresh.wheels) {
                w.hub = fw.hub;
            }
        }
        let stand = a + f * 2.0 + side * 7.0;
        Some((Vec3::new(stand.x, world.height(stand.x, stand.z), stand.z), -side))
    }

    /// Capture set-up: the lineup, then one car (the Bronco if present)
    /// moved 30 m back down the road, aimed at the side of the first car in
    /// the row (the Crown Victoria if present). Returns where to stand to get in.
    pub fn crash_course(&mut self, lay: &Layout, world: &dyn WorldQuery) -> Option<Vec3> {
        let pick = |g: &Self, id: &str, not: Option<usize>| (0..g.cars.len()).find(|&i| Some(i) != not && g.model(i).is_some_and(|m| m.def.id == id));
        let target = pick(self, "crownvic", None).unwrap_or(0);
        if target != 0 {
            self.swap_cars(0, target);
        }
        self.line_up(lay, world)?;
        let driver = pick(self, "bronco", Some(0)).unwrap_or(1.min(self.cars.len() - 1));
        let t = &self.cars[0];
        let side = t.forward();
        let f = Vec3::new(side.z, 0.0, -side.x);
        let start = t.pos - f * 30.0 + side * 0.4;
        let yaw = f.x.atan2(f.z);
        let fresh = Vehicle::with_spec(self.cars[driver].archetype, self.cars[driver].spec, start, yaw, world);
        let c = &mut self.cars[driver];
        c.pos = fresh.pos;
        c.rot = fresh.rot;
        for (w, fw) in c.wheels.iter_mut().zip(fresh.wheels) {
            w.hub = fw.hub;
        }
        let d = c.exit_point();
        Some(Vec3::new(d.x, world.height(d.x, d.z), d.z))
    }

    /// Capture set-up: the first two cars on the straightest stretch of the coast road, one going
    /// `kmh` and the other turning across in front of it at 40. Returns where to stand at the
    /// roadside to see it, and which way to face.
    pub fn clash_course(&mut self, lay: &Layout, world: &dyn WorldQuery, kmh: f32) -> Option<(Vec3, Vec3)> {
        const LONG: f32 = 90.0;
        let ring = lay.roads.iter().filter(|r| matches!(r.kind, RoadKind::Asphalt)).max_by_key(|r| r.pts.len())?;
        let (pts, n) = (&ring.pts, ring.pts.len());
        let far = |k: usize| {
            let mut run = 0.0;
            (1..n).find(|&j| {
                run += pts[(k + j - 1) % n].distance(pts[(k + j) % n]);
                run > LONG
            })
        };
        // how far the road strays from a straight line, sideways and up
        let strays = |k: usize| {
            let j = far(k)?;
            let (a, b) = (pts[k], pts[(k + j) % n]);
            let along = (b - a).normalize_or_zero();
            let most = (0..=j).map(|m| pts[(k + m) % n] - a).map(|v| (v - along * v.dot(along)).length()).fold(0.0, f32::max);
            Some((k, j, most + 20.0 * along.y.abs()))
        };
        let (k, j, _) = (0..n).filter_map(strays).min_by(|a, b| a.2.total_cmp(&b.2))?;
        let (a, b) = (pts[k], pts[(k + j) % n]);
        let f = Vec3::new(b.x - a.x, 0.0, b.z - a.z).normalize();
        let (yaw, across) = (f.x.atan2(f.z), Vec3::new(f.z, 0.0, -f.x));
        let half = self.cars.first()?.spec.half_extents[2];
        // both are this far (s) from where they meet
        let before = 0.5;
        let meet = a + f * (kmh / 3.6 * before + 4.0);
        let turning = across * -(0.8 + 40.0 / 3.6 * before) + f * (half + 1.6);
        for (i, (at, yaw, kmh)) in [(a + f * 4.0, yaw, kmh), (meet + turning, yaw + std::f32::consts::FRAC_PI_2, 40.0)].into_iter().enumerate() {
            let shell = self.cars.get(i)?.shell()?.pattern().clone();
            let mut c = Vehicle::from_parts(shell, at, yaw, world);
            c.vel = c.forward() * (kmh / 3.6);
            let turns = kmh / 3.6 / c.spec.wheel_radius_m;
            c.wheels.iter_mut().for_each(|w| w.omega = turns);
            self.cars[i] = c;
            self.autopilot.insert(i, VehicleInput::default());
        }
        let stand = meet + f * 14.0 - across * 9.0;
        let look = (meet + f * 7.0 - stand).with_y(0.0).normalize();
        Some((Vec3::new(stand.x, world.height(stand.x, stand.z), stand.z), look))
    }

    /// Where the player is: metal that folds further away than [`CLOSE`] is followed in coarser steps.
    pub fn seen_from(&mut self, player: Vec3) {
        self.cars.iter_mut().for_each(|c| c.far = c.pos.distance_squared(player) > CLOSE * CLOSE);
    }

    /// How far a crash has pushed the steering wheel of car `i` out of its place (frame of the car).
    #[must_use]
    pub fn wheel_pushed(&self, i: usize) -> Vec3 {
        self.parts.lock().unwrap_or_else(std::sync::PoisonError::into_inner).get(&i).map_or(Vec3::ZERO, parts::PartsSkin::wheel_pushed)
    }

    /// Slow every car to a third for this long (s): the instant of a hard hit.
    pub fn hold(&mut self, seconds: f32) {
        self.held = self.held.max((seconds / foreplay_gameplay::SIM_DT) as u32);
    }

    /// Swap two cars (with their liveries and models).
    pub fn swap_cars(&mut self, a: usize, b: usize) {
        self.cars.swap(a, b);
        self.liveries.swap(a, b);
        self.skins_mut().swap(a, b);
        // drawn anew
        self.parts.get_mut().unwrap_or_else(std::sync::PoisonError::into_inner).retain(|k, _| *k != a && *k != b);
    }

    /// The car whose door is within [`ENTER_RANGE`] of `pos`, nearest first.
    #[must_use]
    pub fn nearest_enterable(&self, pos: Vec3) -> Option<usize> {
        self.cars
            .iter()
            .enumerate()
            // traffic cars can be taken over (the AI lets go)
            .filter(|(i, c)| !c.occupied || self.autopilot.contains_key(i))
            .map(|(i, c)| {
                let door = c.exit_point();
                let d = Vec2::new(door.x - pos.x, door.z - pos.z).length().min(Vec2::new(c.pos.x - pos.x, c.pos.z - pos.z).length() - 1.0);
                (i, d, (door.y - pos.y).abs())
            })
            .filter(|&(_, d, dy)| d < ENTER_RANGE && dy < 2.5)
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(i, _, _)| i)
    }

    /// The door, hood or lid at hand for somebody at `pos`, or in car `own`: which car, which door.
    #[must_use]
    pub fn door_at(&self, pos: Vec3, own: Option<usize>) -> Option<(usize, usize)> {
        const HAND: f32 = 1.1;
        let near = |i: &usize| own.map_or_else(|| self.cars[*i].pos.distance(pos) < 6.0, |o| o == *i);
        (0..self.cars.len()).filter(near).find_map(|i| Some((i, self.cars[i].door_near(pos, HAND)?)))
    }

    /// How many cars stand and are left alone.
    #[must_use]
    pub fn resting(&self) -> usize {
        self.rests.iter().filter(|r| r.quiet > 120).count()
    }

    /// Step every car one 120 Hz tick. `driven` is the car the player sits
    /// in and its input; the others stay parked (brake + handbrake).
    pub fn step_120hz(&mut self, driven: Option<(usize, &VehicleInput)>, world: &dyn WorldQuery) {
        self.receive(world);
        if self.held > 0 {
            self.held -= 1;
            // one tick in three
            if self.held % 3 != 0 {
                self.cars.iter_mut().for_each(Vehicle::hush);
                return;
            }
        }
        let idle = VehicleInput::default();
        self.ticks = self.ticks.wrapping_add(1);
        self.rests.resize(self.cars.len(), Rest::default());
        for (i, (car, rest)) in self.cars.iter_mut().zip(&mut self.rests).enumerate() {
            let used = driven.is_some_and(|(d, _)| d == i) || self.autopilot.contains_key(&i);
            // a car that stands goes on in one tick of eight, so that it still notices the world
            if rest.still(car, used) && !(self.ticks as usize + i).is_multiple_of(8) {
                car.hush();
                continue;
            }
            let inp = match driven {
                Some((d, inp)) if d == i => {
                    car.occupied = true;
                    inp
                }
                _ => {
                    // an AI driver sits in autopilot cars (the rig ignores input otherwise)
                    let ai = self.autopilot.get(&i);
                    car.occupied = ai.is_some();
                    ai.unwrap_or(&idle)
                }
            };
            car.step_120hz(inp, world);
            rest.seen = Some(Rest::state(car));
        }
        let n = self.cars.len();
        for i in 0..n {
            for j in i + 1..n {
                let (lo, hi) = self.cars.split_at_mut(j);
                collide_cars(&mut lo[i], &mut hi[0]);
            }
        }
        self.step_shards(world);
    }

    fn step_shards(&mut self, world: &dyn WorldQuery) {
        let dt = foreplay_gameplay::SIM_DT;
        let mut new = Vec::new();
        for (ci, car) in self.cars.iter().enumerate() {
            for e in car.events() {
                if let VehicleEvent::Impact { point, impulse, .. } = e
                    && *impulse > 8000.0
                {
                    for s in 0..(impulse / 700.0).min(70.0) as u32 {
                        let h = |k: u32| (((s.wrapping_mul(2_654_435_761) ^ (k + 7 * ci as u32).wrapping_mul(40_503)) >> 5) % 1000) as f32 / 500.0 - 1.0;
                        new.push(GlassShard {
                            pos: *point + Vec3::new(h(1), h(2) * 0.4, h(3)) * 0.5,
                            vel: car.vel * (0.6 + 0.4 * h(4)) + Vec3::new(h(5), 0.6 + 0.6 * h(6), h(7)) * 6.0,
                            axis: Vec3::new(h(8), h(9), h(10)).normalize_or(Vec3::X),
                            angle: h(11) * 3.0,
                            spin: h(12) * 25.0,
                            size: 0.010 + 0.036 * h(13).abs() * h(14).abs(),
                            age: 0.0,
                            look: CRUMBS[s as usize % CRUMBS.len()],
                        });
                    }
                }
                if let VehicleEvent::GlassShattered { pane, .. } = e {
                    // shards from the pane's own triangles
                    let pts: Vec<Vec3> = if let Some(s) = car.shell() {
                        s.pane(*pane)
                    } else {
                        let Some(m) = self.skins.get_mut().unwrap_or_else(std::sync::PoisonError::into_inner).get(ci).and_then(|s| s.as_ref().map(|s| s.model.clone())) else { continue };
                        let region = fit::Region::Glass(*pane);
                        m.pieces.iter().filter(|p| p.region == region).flat_map(|p| p.positions.iter().copied()).collect()
                    };
                    if pts.is_empty() {
                        continue;
                    }
                    let n = 28;
                    for s in 0..n {
                        let lp = pts[(s * 7919 + ci * 31) % pts.len()];
                        let wp = car.pos + car.rot * lp;
                        let h = |k: u32| ((((s as u32).wrapping_mul(2_654_435_761) ^ k.wrapping_mul(40_503)) % 1000) as f32 / 1000.0) * 2.0 - 1.0;
                        let out = (car.rot * Vec3::new(lp.x, 0.0, lp.z)).normalize_or(Vec3::Y);
                        new.push(GlassShard {
                            pos: wp,
                            vel: car.vel * 0.6 + out * (1.5 + h(1).abs() * 2.0) + Vec3::new(h(2), 1.5 + h(3).abs() * 2.0, h(4)),
                            axis: Vec3::new(h(5), h(6), h(7)).normalize_or(Vec3::X),
                            angle: h(8) * 3.0,
                            spin: h(9) * 14.0,
                            size: 0.035 + h(10).abs() * 0.06,
                            age: 0.0,
                            look: GLASS,
                        });
                    }
                }
            }
        }
        self.shards.extend(new);
        if self.shards.len() > MAX_SHARDS {
            let cut = self.shards.len() - MAX_SHARDS;
            self.shards.drain(..cut);
        }
        for s in &mut self.shards {
            s.age += dt;
            let g = world.ground_below(s.pos + Vec3::Y * 0.3);
            if s.pos.y > g + 0.01 || s.vel.y > 0.0 {
                s.vel.y -= 9.81 * dt;
                s.pos += s.vel * dt;
                s.angle += s.spin * dt;
                if s.pos.y < g + 0.01 {
                    s.pos.y = g + 0.01;
                    s.vel = Vec3::new(s.vel.x * 0.35, -s.vel.y * 0.2, s.vel.z * 0.35);
                    s.spin *= 0.4;
                }
            }
        }
        self.shards.retain(|s| s.age < SHARD_LIFE);
    }

    /// One mesh with every glass shard (world space).
    #[must_use]
    pub fn shard_mesh(&self) -> Option<Mesh> {
        if self.shards.is_empty() {
            return None;
        }
        let mut m = Mesh::default();
        for s in &self.shards {
            let q = bevy_math::Quat::from_axis_angle(s.axis, s.angle);
            for [a, b, c] in chip(s) {
                let n = (q * (b - a).cross(c - a)).normalize_or(Vec3::Y).to_array();
                let base = m.vertices.len() as u32;
                for p in [a, b, c] {
                    m.vertices.push(Vertex { pos: (s.pos + q * p).to_array(), normal: n, uv: [0.0; 2], color: s.look.1, mat: s.look.0, aux: 0.0, wind: 0.0, ao: 1.0 });
                }
                m.indices.extend_from_slice(&[base, base + 1, base + 2]);
            }
        }
        Some(m)
    }

    /// Events car `i` raised during the last step.
    #[must_use]
    pub fn events(&self, i: usize) -> &[VehicleEvent] {
        self.cars.get(i).map_or(&[], |c| c.events())
    }

    #[must_use]
    pub fn chase_camera(&self, i: usize) -> ChaseCamera {
        self.cars[i].chase_camera()
    }

    /// Island meshes for every car part and debris piece (imported cars'
    /// textured pieces are dropped: use [`Garage::draws_all`]).
    #[must_use]
    pub fn draws(&self) -> Vec<DynDraw> {
        self.draws_all(None).0
    }

    /// Island meshes and textured meshes for every car, debris piece and shard, as seen from
    /// here through a lens of so many degrees; without it everything is drawn whole.
    #[must_use]
    pub fn draws_all(&self, eye: Option<(Vec3, f32)>) -> (Vec<DynDraw>, Vec<TexturedDraw>) {
        let mut cache = self.cache.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut skins = self.skins.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut out = Vec::new();
        let mut tex = Vec::new();
        let mut parts = self.parts.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        // of the cars that fold in this moment the one furthest behind is bent anew, the others wait
        let far = |i: usize| eye.map_or(0.0, |(at, fov)| parts::looks(at.distance(self.cars[i].pos), fov));
        let behind = |parts: &HashMap<usize, parts::PartsSkin>, i: usize| parts.get(&i)?.behind(self.cars[i].shell()?).filter(|_| far(i) <= parts::DENTS);
        let turn = (0..self.cars.len()).filter_map(|i| behind(&parts, i).map(|n| (n, i))).max_by_key(|x| x.0).map(|x| x.1);
        for (i, (car, livery)) in self.cars.iter().zip(&self.liveries).enumerate() {
            if let Some(Some(skin)) = skins.get_mut(i) {
                skin.draws(car, &mut out, &mut tex);
                continue;
            }
            if let Some(shell) = car.shell() {
                let waits = turn != Some(i) && behind(&parts, i).is_some();
                parts.entry(i).or_default().draws(car, shell, waits, far(i), &self.afar, &mut tex);
                continue;
            }
            for part in car.render_parts() {
                let color = if part.material == RenderMaterial::Paint { *livery } else { part.color };
                let key = (Arc::as_ptr(&part.mesh) as usize, part.material as u8, color.map(f32::to_bits));
                let mesh = cache
                    .entry(key)
                    .or_insert_with(|| (part.mesh.clone(), Arc::new(part_to_mesh(&part.mesh, part.material, color))))
                    .1
                    .clone();
                out.push(DynDraw { skin: None, mesh, model: part.model });
            }
        }
        // drop meshes no car part refers to any more (dented / replaced)
        if cache.len() > 256 {
            cache.retain(|_, (pm, _)| Arc::strong_count(pm) > 1);
        }
        if let Some(m) = self.shard_mesh() {
            out.push(DynDraw { skin: None, mesh: Arc::new(m), model: bevy_math::Mat4::IDENTITY });
        }
        // winch lines: a steel cable from the bumper to the anchor, sagging
        // when slack
        for car in &self.cars {
            let Some(w) = &car.winch else { continue };
            let (a, b) = (car.winch_hook(), w.anchor);
            let slack = (w.len - a.distance(b)).max(0.0);
            let sag = (0.02 + slack * 0.35).min(1.2) * (1.0 - (w.tension / 4000.0).min(1.0));
            let mut m = Mesh::default();
            let paint = crate::mesh::Paint::new(mat::METAL, [0.32, 0.33, 0.35]);
            let n = 12;
            let at = |k: usize| {
                let u = k as f32 / n as f32;
                a.lerp(b, u) - Vec3::Y * sag * 4.0 * u * (1.0 - u)
            };
            for k in 0..n {
                let (p, q) = (at(k), at(k + 1));
                let d = q - p;
                let len = d.length().max(1e-3);
                let rot = bevy_math::Quat::from_rotation_arc(Vec3::Z, d / len);
                m.cuboid(bevy_math::Mat4::from_rotation_translation(rot, (p + q) * 0.5), Vec3::new(0.012, 0.012, len * 0.5), &paint);
            }
            out.push(DynDraw { skin: None, mesh: Arc::new(m), model: bevy_math::Mat4::IDENTITY });
        }
        (out, tex)
    }
}

impl Default for Garage {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod model_tests;

#[cfg(test)]
mod dump {
    #[test]
    #[ignore]
    fn dump_models() {
        let Some(root) = crate::play::asset_root() else { return };
        for dir in [std::env::var("FP_DUMP_DIR").unwrap_or_else(|_| "weapons".into())] {
            let mut files: Vec<_> = std::fs::read_dir(root.join(dir)).unwrap().filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.extension().is_some_and(|e| e == "glb")).collect();
            files.sort();
            for f in files {
                match super::glb::load_cached(&f) {
                    Ok(m) => {
                        let (lo, hi) = m.bounds();
                        println!("== {} tris {} prims {} lo {lo:.3} hi {hi:.3}", f.display(), m.triangle_count(), m.prims.len());
                        for n in m.nodes.iter().filter(|n| { let l = n.name.to_ascii_lowercase(); l.contains("wrist") || l.contains("hand_") || l.contains("trigger") || l.contains("camera") || l.contains("muzzle") || l.starts_with("root") || l.contains("armature") }) {
                            println!("   node {} at {:.3}", n.name, n.world.transform_point3(bevy_math::Vec3::ZERO));
                        }
                        if let Ok(dir) = std::env::var("FP_DUMP_PTS") {
                            let mut out = String::new();
                            for (pi, p) in m.prims.iter().enumerate() {
                                for v in p.positions.iter().step_by(3) {
                                    out += &format!("{pi} {} {} {}\n", v.x, v.y, v.z);
                                }
                            }
                            let _ = std::fs::write(format!("{dir}/{}.txt", f.file_stem().unwrap().to_string_lossy()), out);
                        }
                        for p in m.prims.iter().take(12) {
                            let (mut a, mut b) = (bevy_math::Vec3::splat(1e9), bevy_math::Vec3::splat(-1e9));
                            for v in &p.positions { a = a.min(*v); b = b.max(*v); }
                            println!("   {:?} mat {} bc {:?} blend {} tex {} col {} paint {} n {} lo {a:.2} hi {b:.2}", &p.path[..p.path.len().min(3)], p.material.name, p.material.base_color, p.material.blend, p.material.albedo.is_some(), p.colors.is_some(), p.paint.is_some(), p.indices.len()/3);
                        }
                    }
                    Err(e) => println!("!! {e}"),
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::play::world::{test_layout, IslandWorld};
    use foreplay_gameplay::SIM_DT;

    #[test]
    fn parks_four_distinct_cars_on_island_roads_that_settle() {
        let lay = test_layout();
        let w = IslandWorld::new(lay);
        let mut g = Garage::spawn_procedural(lay, &w);
        assert_eq!(g.cars.len(), 4, "spawned {}", g.cars.len());
        for i in 0..4 {
            for j in i + 1..4 {
                assert_ne!(g.liveries[i], g.liveries[j]);
            }
        }
        let start: Vec<Vec3> = g.cars.iter().map(|c| c.pos).collect();
        for _ in 0..(3.0 / SIM_DT) as usize {
            g.step_120hz(None, &w);
        }
        for (c, s) in g.cars.iter().zip(&start) {
            assert!(c.pos.distance(*s) < 1.0, "parked car moved {s:?} -> {:?}", c.pos);
            assert!(!c.is_flipped());
            let ground = w.ground_below(c.pos + Vec3::Y);
            assert!(c.pos.y - ground > 0.2 && c.pos.y - ground < 1.5, "ride height {}", c.pos.y - ground);
            assert_eq!(c.damage.impacts, 0, "parked car took damage");
        }
        let draws = g.draws();
        assert!(draws.len() >= 4 * 10);
        assert!(draws.iter().all(|d| d.model.is_finite() && !d.mesh.indices.is_empty()));
        assert!(draws.iter().any(|d| d.mesh.vertices[0].mat == mat::GLOSS_PAINT && d.mesh.vertices[0].color == LIVERIES[1]));
        // second call reuses the cached meshes
        let again = g.draws();
        assert!(Arc::ptr_eq(&draws[0].mesh, &again[0].mesh));
    }

    #[test]
    fn parked_cars_rest_until_something_moves_them() {
        let lay = test_layout();
        let w = IslandWorld::new(lay);
        let mut g = Garage::spawn_procedural(lay, &w);
        for _ in 0..(12.0 / SIM_DT) as usize {
            g.step_120hz(None, &w);
        }
        assert_eq!(g.resting(), 4);
        let stood: Vec<Vec3> = g.cars.iter().map(|c| c.pos).collect();
        for _ in 0..(5.0 / SIM_DT) as usize {
            g.step_120hz(None, &w);
        }
        for (c, s) in g.cars.iter().zip(&stood) {
            assert!(c.pos.distance(*s) < 0.02, "{s} to {}", c.pos);
        }
        // a push
        g.cars[1].vel += Vec3::Y * 2.0;
        g.step_120hz(None, &w);
        assert_eq!(g.resting(), 3);
        // lifted off the ground it falls in every tick, like any car
        g.cars[2].pos.y += 1.0;
        let (from, ticks) = (g.cars[2].pos.y, 24);
        for _ in 0..ticks {
            g.step_120hz(None, &w);
        }
        assert!(from - g.cars[2].pos.y > 0.12, "fell {}", from - g.cars[2].pos.y);
        // somebody gets in
        let gas = VehicleInput { throttle: 1.0, ..VehicleInput::default() };
        g.step_120hz(Some((0, &gas)), &w);
        assert!(g.cars[0].occupied);
        assert_eq!(g.rests[0].quiet, 0);
    }

    #[test]
    fn enter_drive_and_ram_another_car() {
        let lay = test_layout();
        let w = IslandWorld::new(lay);
        let mut g = Garage::spawn_procedural(lay, &w);
        let door = g.cars[0].exit_point();
        assert_eq!(g.nearest_enterable(door), Some(0));
        assert_eq!(g.nearest_enterable(door + Vec3::new(40.0, 0.0, 40.0)), None);
        // park car 1 across the coast road 14 m ahead of car 3 and drive into it
        let f = g.cars[3].forward();
        let p = g.cars[3].pos + Vec3::new(f.x, 0.0, f.z).normalize() * 14.0;
        let yaw = g.cars[3].yaw() + std::f32::consts::FRAC_PI_2;
        g.cars[1] = Vehicle::new(VehicleArchetype::VanguardMuscle, p, yaw, &w);
        let go = VehicleInput { throttle: 1.0, ..Default::default() };
        let mut hit = false;
        for _ in 0..(5.0 / SIM_DT) as usize {
            g.step_120hz(Some((3, &go)), &w);
            hit |= g.events(1).iter().any(|e| matches!(e, VehicleEvent::Impact { .. }));
        }
        assert!(hit, "no car-to-car impact: car3 {:?} imp {} car1 {:?} start {p:?}", g.cars[3].pos, g.cars[3].damage.impacts, g.cars[1].pos);
        assert!(g.cars[3].occupied && !g.cars[1].occupied);
        assert!(g.cars[1].damage.impacts > 0);
        let cam = g.chase_camera(3);
        assert!(cam.eye.is_finite() && cam.eye.distance(g.cars[3].pos) < 15.0);
    }
}
