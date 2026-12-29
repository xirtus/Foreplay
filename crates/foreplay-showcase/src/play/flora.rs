//! Knockable roadside palms and street lamps.
//!
//! The static instanced sets cannot change once the renderer has them, so
//! before the play scene is shared, [`extract`] lifts the palms that stand
//! by a road and every street lamp out of their sets into [`Flora`], which
//! draws them itself and reacts to cars: a slow nudge bends a palm (a damped
//! spring) and the car stops against the trunk; a fast hit snaps it and the
//! crown topples over; a lamp folds over at its base. Big hardwoods stay in
//! the static sets and stop cars cold. While standing, each item is a world
//! collider for people and props ([`IslandWorld::register_flora`]); cars
//! step against a world without them and meet them here instead.

use super::smash::SmashFx;
use super::world::IslandWorld;
use super::DynDraw;
use crate::mesh::{mat, Instance, Mesh};
use crate::scene::Scene;
use bevy_math::{Mat4, Quat, Vec2, Vec3};
use foreplay_gameplay::{Vehicle, WorldQuery};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FloraKind {
    Palm,
    Lamp,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum State {
    Standing,
    /// Snapped near the base, toppling about `axis` (angle from upright).
    Felled { axis: Vec3, angle: f32, vel: f32 },
    /// Folded over at the base plate.
    Folded { axis: Vec3, angle: f32, vel: f32 },
}

#[derive(Clone, Debug)]
struct Item {
    kind: FloraKind,
    mesh: usize,
    inst: Instance,
    /// Trunk radius (m) and height of the top.
    radius: f32,
    height: f32,
    /// Lean (radians about x / z, world) and its rate: the bending spring.
    bend: Vec2,
    bend_v: Vec2,
    state: State,
}

/// One car strike, for the FX layer.
#[derive(Clone, Copy, Debug)]
pub struct FloraHit {
    pub pos: Vec3,
    pub vel: Vec3,
    pub impulse: f32,
    pub fx: SmashFx,
    pub broke: bool,
}

#[derive(Debug, Default)]
pub struct Flora {
    items: Vec<Item>,
    /// Shared only with the colliders of the island this batch came from.
    standing: Arc<[AtomicBool]>,
    /// Each from so many metres on, nearest first.
    meshes: Vec<Vec<(f32, Arc<Mesh>)>>,
    hits: Vec<FloraHit>,
}

/// Palms within this distance of a road's edge become knockable.
const ROADSIDE: f32 = 7.0;

/// Lift roadside palms and the street lamps out of `scene`'s instanced sets
/// (call before the scene is shared with the renderer) and keep them for
/// [`take`]. Registers their standing colliders.
pub fn extract(scene: &mut Scene) {
    // road segments in a coarse grid
    let cell = 24.0f32;
    let mut grid: std::collections::HashMap<(i32, i32), Vec<(Vec2, Vec2, f32)>> = std::collections::HashMap::new();
    for r in &scene.layout.roads {
        for w in r.pts.windows(2) {
            let (a, b) = (Vec2::new(w[0].x, w[0].z), Vec2::new(w[1].x, w[1].z));
            let lo = a.min(b) - Vec2::splat(ROADSIDE + r.width);
            let hi = a.max(b) + Vec2::splat(ROADSIDE + r.width);
            for i in (lo.x / cell).floor() as i32..=(hi.x / cell).floor() as i32 {
                for j in (lo.y / cell).floor() as i32..=(hi.y / cell).floor() as i32 {
                    grid.entry((i, j)).or_default().push((a, b, r.width * 0.5));
                }
            }
        }
    }
    let roadside = |p: Vec2| {
        grid.get(&((p.x / cell).floor() as i32, (p.y / cell).floor() as i32)).is_some_and(|segs| {
            segs.iter().any(|&(a, b, half)| {
                let ab = b - a;
                let t = ((p - a).dot(ab) / ab.length_squared().max(1e-6)).clamp(0.0, 1.0);
                p.distance(a + ab * t) < half + ROADSIDE
            })
        })
    };
    let mut flora = Flora::default();
    for set in &mut scene.content.instanced {
        let kind = if set.name.starts_with("palm_") {
            FloraKind::Palm
        } else if set.name == "town_street_lamp" || set.name == "town_plaza_lamp" {
            FloraKind::Lamp
        } else {
            continue;
        };
        // trunk radius near the ground and overall height of the prototype
        let mut r = 0.0f32;
        let mut top = 0.0f32;
        for v in &set.mesh.vertices {
            let p = Vec3::from(v.pos);
            top = top.max(p.y);
            if p.y < 1.2 && (kind == FloraKind::Lamp || v.mat == mat::BARK) {
                r = r.max(Vec2::new(p.x, p.z).length());
            }
        }
        let r = r.clamp(0.08, 0.5);
        let mut keep = Vec::with_capacity(set.instances.len());
        let mi = flora.meshes.len();
        let mut took = false;
        for inst in set.instances.drain(..) {
            let p = Vec2::new(inst.pos.x, inst.pos.z);
            if kind == FloraKind::Lamp || roadside(p) {
                took = true;
                flora.items.push(Item {
                    kind,
                    mesh: mi,
                    inst,
                    radius: (r * inst.scale.x.max(inst.scale.z)).max(0.1),
                    height: top * inst.scale.y,
                    bend: Vec2::ZERO,
                    bend_v: Vec2::ZERO,
                    state: State::Standing,
                });
            } else {
                keep.push(inst);
            }
        }
        set.instances = keep;
        if took {
            let near = std::iter::once((0.0, Arc::new(set.mesh.clone())));
            flora.meshes.push(near.chain(set.far.iter().map(|(d, m)| (*d, Arc::new(m.clone())))).collect());
        }
    }
    flora.standing = IslandWorld::register_flora(&scene.layout, &flora.items.iter().map(|it| {
        (Vec2::new(it.inst.pos.x, it.inst.pos.z), it.radius, it.inst.pos.y - 0.5, it.inst.pos.y + it.height)
    }).collect::<Vec<_>>());
    eprintln!("[flora] {} knockable palms, {} lamps", flora.items.iter().filter(|i| i.kind == FloraKind::Palm).count(), flora.items.iter().filter(|i| i.kind == FloraKind::Lamp).count());
    *scene.layout.collision.extracted.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(flora);
}

/// The flora [`extract`] lifted out (empty when it never ran).
pub fn take(lay: &crate::layout::Layout) -> Flora {
    lay.collision.extracted.lock().unwrap_or_else(std::sync::PoisonError::into_inner).take().unwrap_or_default()
}

impl Flora {
    #[must_use]
    pub fn len(&self) -> usize {
        self.items.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// Standing / knocked counts (palms, lamps).
    #[must_use]
    pub fn knocked(&self) -> (usize, usize) {
        let k = |kind| self.items.iter().filter(|i| i.kind == kind && i.state != State::Standing).count();
        (k(FloraKind::Palm), k(FloraKind::Lamp))
    }

    /// Standing items of `kind` (base points).
    #[must_use]
    pub fn standing(&self, kind: FloraKind) -> Vec<Vec3> {
        self.items.iter().filter(|i| i.kind == kind && i.state == State::Standing).map(|i| i.inst.pos).collect()
    }

    pub fn take_hits(&mut self) -> Vec<FloraHit> {
        std::mem::take(&mut self.hits)
    }

    /// One tick: car strikes, bending springs, toppling trunks, folding lamps.
    pub fn step(&mut self, cars: &mut [Vehicle], world: &dyn WorldQuery, dt: f32) {
        for car in cars.iter_mut() {
            let speed = car.vel.length();
            if speed < 0.3 {
                continue;
            }
            let [hx, _, hz] = car.spec.half_extents;
            let reach = Vec2::new(hx, hz).length() + 0.6;
            let inv = car.rot.inverse();
            let c2 = Vec2::new(car.pos.x, car.pos.z);
            for (idx, it) in self.items.iter_mut().enumerate() {
                if it.state != State::Standing {
                    continue;
                }
                let base = it.inst.pos;
                if c2.distance(Vec2::new(base.x, base.z)) > reach + it.radius {
                    continue;
                }
                // trunk at bumper height in the car frame
                let p = Vec3::new(base.x, car.pos.y, base.z);
                let l = inv * (p - car.pos);
                let (ox, oz) = (hx + it.radius - l.x.abs(), hz + it.radius - l.z.abs());
                if ox <= 0.0 || oz <= 0.0 || base.y > car.pos.y + 0.8 {
                    continue;
                }
                // push direction (world, car -> trunk) along the shallow axis
                let nl = if oz < ox { Vec3::new(0.0, 0.0, l.z.signum()) } else { Vec3::new(l.x.signum(), 0.0, 0.0) };
                let n = car.rot * nl;
                let n = Vec3::new(n.x, 0.0, n.z).normalize_or(Vec3::X);
                let vn = car.vel.dot(n);
                let depth = ox.min(oz);
                if vn <= 0.0 {
                    // resting against it: just keep out
                    car.pos -= n * depth * 0.5;
                    continue;
                }
                let m = car.spec.mass_kg;
                // it goes over mostly the way the car is travelling
                let travel = Vec3::new(car.vel.x, 0.0, car.vel.z).normalize_or(n);
                let axis = Vec3::Y.cross((travel * 0.75 + n * 0.25).normalize_or(n)).normalize_or(Vec3::X);
                let (snap, keep, fx) = match it.kind {
                    // a palm trunk snaps above ~22 km/h, a lamp folds above ~11
                    FloraKind::Palm => (6.0, 0.72, SmashFx::Leaves),
                    FloraKind::Lamp => (3.0, 0.86, SmashFx::Sparks),
                };
                if vn > snap {
                    car.vel -= n * vn * (1.0 - keep);
                    car.trauma = (car.trauma + 0.25).min(1.0);
                    let w0 = vn / it.height.max(1.0) * 0.6;
                    it.state = match it.kind {
                        FloraKind::Palm => State::Felled { axis, angle: 0.05, vel: w0 },
                        FloraKind::Lamp => State::Folded { axis, angle: 0.05, vel: w0 * 2.5 },
                    };
                    if let Some(standing) = self.standing.get(idx) {
                        standing.store(false, Ordering::Relaxed);
                    }
                    self.hits.push(FloraHit { pos: Vec3::new(base.x, car.pos.y, base.z), vel: n * vn, impulse: m * vn * (1.0 - keep), fx, broke: true });
                } else {
                    // the trunk springs and holds: the car stops against it
                    car.pos -= n * depth;
                    car.vel -= n * vn * 1.15;
                    let kick = Vec2::new(n.x, n.z) * vn * 0.08;
                    it.bend_v += kick;
                    if vn > 1.5 {
                        car.trauma = (car.trauma + 0.12).min(1.0);
                        self.hits.push(FloraHit { pos: Vec3::new(base.x, car.pos.y, base.z), vel: n * vn * 0.3, impulse: m * vn * 0.4, fx, broke: false });
                    }
                }
            }
        }
        let g = 9.81f32;
        for it in &mut self.items {
            match &mut it.state {
                State::Standing => {
                    // damped bending spring (palms whip back, lamps barely move)
                    let (k, c) = if it.kind == FloraKind::Palm { (14.0, 2.2) } else { (80.0, 12.0) };
                    it.bend_v += (-it.bend * k - it.bend_v * c) * dt;
                    it.bend += it.bend_v * dt;
                    it.bend = it.bend.clamp_length_max(0.45);
                }
                State::Felled { axis, angle, vel } | State::Folded { axis, angle, vel } => {
                    let folded = it.kind == FloraKind::Lamp;
                    let len = it.height.max(1.0);
                    // a rod about its base: theta'' = 3g/(2L) sin(theta)
                    let rest = if folded { 1.2 } else { rest_angle(world, it.inst.pos, *axis, len) };
                    if *angle < rest {
                        *vel += 1.5 * g / len * angle.sin() * dt;
                        *angle += *vel * dt;
                    }
                    if *angle >= rest {
                        *angle = rest;
                        *vel = -*vel * 0.18;
                        if vel.abs() < 0.05 {
                            *vel = 0.0;
                        }
                    }
                    let _ = axis;
                }
            }
        }
    }

    /// Draws for everything within `range` of the eye.
    /// Capsules `(base, tip, radius)` of the knocked trunks and folded lamps
    /// within `range` of `near` (standing ones collide through the world).
    /// The third-person camera keeps clear of them.
    pub fn knocked_capsules(&self, near: Vec3, range: f32) -> Vec<(Vec3, Vec3, f32)> {
        self.items
            .iter()
            .filter(|it| it.inst.pos.distance(near) < range + it.height)
            .filter_map(|it| match it.state {
                State::Standing => None,
                State::Felled { axis, angle, .. } | State::Folded { axis, angle, .. } => {
                    let base = it.inst.pos;
                    let len = it.height.max(1.0);
                    Some((base, base + Quat::from_axis_angle(axis, angle) * (Vec3::Y * len), it.radius))
                }
            })
            .collect()
    }

    pub fn draws(&self, eye: Vec3, range: f32, out: &mut Vec<DynDraw>) {
        for it in &self.items {
            let far = it.inst.pos.distance(eye);
            if far > range {
                continue;
            }
            let base = it.inst.pos;
            let tilt = match it.state {
                State::Standing => Quat::from_rotation_x(it.bend.y) * Quat::from_rotation_z(-it.bend.x),
                State::Felled { axis, angle, .. } | State::Folded { axis, angle, .. } => Quat::from_axis_angle(axis, angle),
            };
            let model = Mat4::from_translation(base) * Mat4::from_quat(tilt) * Mat4::from_translation(-base) * it.inst.matrix();
            let steps = &self.meshes[it.mesh];
            let mesh = steps[steps.partition_point(|s| s.0 <= far).max(1) - 1].1.clone();
            out.push(DynDraw { skin: None, mesh, model });
        }
    }
}

/// How far a felled trunk of length `len` falls about `axis` before its
/// crown meets the ground (or ~88 deg on the flat).
fn rest_angle(world: &dyn WorldQuery, base: Vec3, axis: Vec3, len: f32) -> f32 {
    let mut a = 0.3f32;
    while a < 1.55 {
        let tip = base + Quat::from_axis_angle(axis, a) * (Vec3::Y * len * 0.8);
        if tip.y < world.height(tip.x, tip.z) + 0.6 {
            return a;
        }
        a += 0.05;
    }
    1.53
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_gameplay::testworld::TestWorld;
    use foreplay_gameplay::VehicleArchetype;

    fn item_at(kind: FloraKind, z: f32) -> Flora {
        let mut f = Flora::default();
        f.meshes.push(vec![(0.0, Arc::new(Mesh::default()))]);
        let (radius, height) = if kind == FloraKind::Palm { (0.2, 11.0) } else { (0.1, 4.5) };
        f.items.push(Item { kind, mesh: 0, inst: Instance::new(Vec3::new(0.0, 0.0, z), 0.0, 1.0), radius, height, bend: Vec2::ZERO, bend_v: Vec2::ZERO, state: State::Standing });
        f
    }

    fn palm_at(z: f32) -> Flora {
        item_at(FloraKind::Palm, z)
    }

    #[test]
    fn overlapping_launches_keep_props_lamps_and_felled_state_on_their_map() {
        use crate::mesh::{Content, InstancedSet, Vertex};
        use crate::play::world::{SolidMat, solid_material_at};
        let map = |x: f32| {
            let set = |name: &str, pos| InstancedSet {
                name: name.into(),
                instances: vec![Instance::new(pos, 0.0, 1.0)],
                mesh: Mesh {
                    vertices: [[-0.1, 0.0, 0.0], [0.1, 4.5, 0.0]].map(|pos| Vertex {
                        pos, ..Vertex::default()
                    }).to_vec(),
                    ..Mesh::default()
                },
                ..InstancedSet::default()
            };
            let mut scene = Scene {
                layout: crate::layout::Layout::with_grid(65, 65, 1.0),
                content: Content {
                    instanced: vec![set("town_street_lamp", Vec3::new(x, 0.0, 6.0)), set("rock", Vec3::X * x)],
                    ..Content::default()
                },
                roads: Mesh::default(),
                inland_water: Mesh::default(),
                atlas: Default::default(),
            };
            extract(&mut scene);
            IslandWorld::register_props(&scene.layout, &scene.content.instanced);
            scene.layout
        };
        let (a, b) = (map(0.0), map(12.0));
        let (mut one, two) = (take(&a), take(&b));
        // Both batches were waiting for their games at the same time.
        assert_eq!(one.standing(FloraKind::Lamp), vec![Vec3::Z * 6.0]);
        assert_eq!(two.standing(FloraKind::Lamp), vec![Vec3::new(12.0, 0.0, 6.0)]);
        let at = |lay: &crate::layout::Layout, x, z| solid_material_at(lay, Vec3::new(x, 1.0, z), 0.05);
        assert_eq!(at(&a, 0.0, 0.0), Some(SolidMat::Stone));
        assert_eq!(at(&a, 12.0, 0.0), None);
        assert_eq!(at(&b, 0.0, 0.0), None);
        assert_eq!(at(&b, 12.0, 0.0), Some(SolidMat::Stone));
        assert_eq!(at(&a, 0.0, 6.0), Some(SolidMat::Metal));
        let flat = TestWorld::flat();
        let mut car = Vehicle::new(VehicleArchetype::ApexGT, Vec3::ZERO, 0.0, &flat);
        car.pos = Vec3::new(0.0, 1.0, 6.0 - car.spec.half_extents[2] + 0.05);
        car.rot = Quat::IDENTITY;
        car.vel = Vec3::Z * 7.0;
        one.step(std::slice::from_mut(&mut car), &flat, 1.0 / 120.0);
        assert_eq!(one.knocked(), (0, 1));
        assert_eq!(at(&a, 0.0, 6.0), None);
        assert_eq!(at(&b, 12.0, 6.0), Some(SolidMat::Metal));
        assert_eq!(two.knocked(), (0, 0));
    }

    #[test]
    fn a_street_lamp_folds_over_and_stays_down() {
        let w = TestWorld::flat();
        let mut f = item_at(FloraKind::Lamp, 6.0);
        let mut car = Vehicle::new(VehicleArchetype::ApexGT, Vec3::ZERO, 0.0, &w);
        car.occupied = true;
        car.vel = Vec3::Z * 7.0;
        let mut cars = [car];
        for _ in 0..360 {
            cars[0].step_120hz(&foreplay_gameplay::VehicleInput::default(), &w);
            f.step(&mut cars, &w, 1.0 / 120.0);
        }
        assert!(matches!(f.items[0].state, State::Folded { angle, .. } if angle > 1.0), "{:?}", f.items[0].state);
        assert_eq!(f.knocked(), (0, 1));
        assert!(!f.take_hits().is_empty());
    }

    #[test]
    fn a_slow_car_stops_against_a_palm_and_a_fast_one_snaps_it() {
        let w = TestWorld::flat();
        let run = |v: f32| {
            let mut f = palm_at(6.0);
            let mut car = Vehicle::new(VehicleArchetype::Outlander4x4, Vec3::ZERO, 0.0, &w);
            car.occupied = true;
            car.vel = Vec3::Z * v;
            let mut cars = [car];
            for _ in 0..240 {
                let c = &mut cars[0];
                c.step_120hz(&foreplay_gameplay::VehicleInput::default(), &w);
                f.step(&mut cars, &w, 1.0 / 120.0);
            }
            (f.items[0].state, cars[0].pos.z)
        };
        let (s, z) = run(2.0);
        assert_eq!(s, State::Standing);
        assert!(z < 6.0 - 2.0, "stopped short of the trunk: {z}");
        let (s, z) = run(12.0);
        assert!(matches!(s, State::Felled { angle, .. } if angle > 0.8), "{s:?}");
        assert!(z > 8.0, "drove through: {z}");
    }
}
