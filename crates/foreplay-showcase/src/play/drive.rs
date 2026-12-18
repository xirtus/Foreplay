//! Drivable cars on the island: `foreplay_gameplay::Vehicle` rigs turned
//! into island meshes ([`DynDraw`]s with the scene's material ids), parked
//! on the town ring, at the harbour and on the coast road.
//!
//! The rig owns physics, damage and its renderer-free part meshes; this
//! module only spawns, steps (with car-to-car contacts), converts meshes
//! (cached per part mesh, so a car costs nothing to redraw until it is
//! dented) and hands out the chase camera.

use super::DynDraw;
use crate::layout::{Layout, RoadKind};
use crate::mesh::{mat, Mesh, Vertex};
use bevy_math::{Vec2, Vec3};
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
}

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

impl Garage {
    /// An empty garage (add cars with [`Garage::push`]).
    #[must_use]
    pub fn new() -> Self {
        Self { cars: Vec::new(), liveries: Vec::new(), cache: Mutex::new(HashMap::new()) }
    }

    pub fn push(&mut self, car: Vehicle, livery: [f32; 4]) -> usize {
        self.cars.push(car);
        self.liveries.push(livery);
        self.cars.len() - 1
    }

    /// Park four cars: two on the town ring road, one at the harbour, one
    /// on the coast road. Spots that a building or prop blocks are skipped.
    #[must_use]
    pub fn spawn_island(lay: &Layout, world: &dyn WorldQuery) -> Self {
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

    /// The car whose door is within [`ENTER_RANGE`] of `pos`, nearest first.
    #[must_use]
    pub fn nearest_enterable(&self, pos: Vec3) -> Option<usize> {
        self.cars
            .iter()
            .enumerate()
            .filter(|(_, c)| !c.occupied)
            .map(|(i, c)| {
                let door = c.exit_point();
                let d = Vec2::new(door.x - pos.x, door.z - pos.z).length().min(Vec2::new(c.pos.x - pos.x, c.pos.z - pos.z).length() - 1.0);
                (i, d, (door.y - pos.y).abs())
            })
            .filter(|&(_, d, dy)| d < ENTER_RANGE && dy < 2.5)
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(i, _, _)| i)
    }

    /// Step every car one 120 Hz tick. `driven` is the car the player sits
    /// in and its input; the others stay parked (brake + handbrake).
    pub fn step_120hz(&mut self, driven: Option<(usize, &VehicleInput)>, world: &dyn WorldQuery) {
        let idle = VehicleInput::default();
        for (i, car) in self.cars.iter_mut().enumerate() {
            let inp = match driven {
                Some((d, inp)) if d == i => {
                    car.occupied = true;
                    inp
                }
                _ => {
                    car.occupied = false;
                    &idle
                }
            };
            car.step_120hz(inp, world);
        }
        let n = self.cars.len();
        for i in 0..n {
            for j in i + 1..n {
                let (lo, hi) = self.cars.split_at_mut(j);
                collide_cars(&mut lo[i], &mut hi[0]);
            }
        }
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

    /// Island meshes for every car part and debris piece.
    #[must_use]
    pub fn draws(&self) -> Vec<DynDraw> {
        let mut cache = self.cache.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut out = Vec::new();
        for (car, livery) in self.cars.iter().zip(&self.liveries) {
            for part in car.render_parts() {
                let color = if part.material == RenderMaterial::Paint { *livery } else { part.color };
                let key = (Arc::as_ptr(&part.mesh) as usize, part.material as u8, color.map(f32::to_bits));
                let mesh = cache
                    .entry(key)
                    .or_insert_with(|| (part.mesh.clone(), Arc::new(part_to_mesh(&part.mesh, part.material, color))))
                    .1
                    .clone();
                out.push(DynDraw { mesh, model: part.model });
            }
        }
        // drop meshes no car part refers to any more (dented / replaced)
        if cache.len() > 256 {
            cache.retain(|_, (pm, _)| Arc::strong_count(pm) > 1);
        }
        out
    }
}

impl Default for Garage {
    fn default() -> Self {
        Self::new()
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
        let mut g = Garage::spawn_island(lay, &w);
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
    fn enter_drive_and_ram_another_car() {
        let lay = test_layout();
        let w = IslandWorld::new(lay);
        let mut g = Garage::spawn_island(lay, &w);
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
