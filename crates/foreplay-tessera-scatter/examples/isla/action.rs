// SPDX-License-Identifier: MPL-2.0
//! The block where things happen: a house made of all its pieces, a car to drive into it, and our
//! giant, Big Crush, who comes when called.

use std::collections::HashMap;
use std::f32::consts::FRAC_PI_2;
use std::sync::{Arc, OnceLock};

use bevy_math::{Mat4, Quat, Vec2, Vec3, Vec3Swizzles as _};
use foreplay_gameplay::vehicle::{PartId, PartMesh, RenderMaterial, RenderPart, VehicleArchetype, VehicleInput};
use foreplay_homestead::breakable::{Breakable, breakable};
use foreplay_homestead::dress::DressOptions;
use foreplay_homestead::look::Look;
use foreplay_homestead::plan::{self, HouseBrief, HouseForm};
use foreplay_hometown::block::{Block, STEP, car_side, house_side};
use foreplay_hometown::creature::{Hide, Pose, visit};
use foreplay_hometown::creature_skin::CreatureSkin;
use foreplay_hometown::frame::Detail;
use foreplay_hometown::ground::Ground;
use foreplay_hometown::assembly::Material;
use foreplay_isla::Isla;
use foreplay_isla::town::{Town, town};
use foreplay_tessera_scatter::{ScatterInstance, ScatterLod, ScatterPrototype, ScatterVertex};

use crate::city::mat;
use crate::house::Scene;
use crate::kit::{COLOURED, Kind, Skin, house_skin, packed};
use crate::render::{Renderer, Res};

/// Half the side of the free ground that a house needs, metres.
const PLOT: f32 = 14.0;
/// Most steps of the block in one picture; a slow computer then shows it slower.
const MOST: u32 = 3;

/// Where the block lies on the island.
#[derive(Clone, Debug)]
struct Site {
    /// Under the middle of the house, on the ground.
    at: Vec3,
    turn: Quat,
    /// Middle of the house in its own plan.
    middle: Vec3,
    /// Roads near it: two ends and half the width.
    roads: Vec<(Vec2, Vec2, f32)>,
}

impl Site {
    fn out(&self, p: Vec3) -> Vec3 {
        self.at + self.turn * (p - self.middle)
    }
    fn matrix(&self) -> Mat4 {
        Mat4::from_rotation_translation(self.turn, self.at) * Mat4::from_translation(-self.middle)
    }
}

static SITE: OnceLock<Site> = OnceLock::new();

/// Ground under a place of the house's plan. The wrecker takes a plain function for this.
fn land(x: f32, y: f32) -> f32 {
    let s = SITE.get().expect("set before the block is made");
    let p = s.out(car_side(Vec3::new(x, y, 0.0)));
    let on_road = s.roads.iter().any(|&(a, b, half)| nearest(a, b, p.xz()).distance(p.xz()) < half);
    crate::city::ground(f64::from(p.x), f64::from(p.z)) as f32 - s.at.y + if on_road { 0.12 } else { 0.0 }
}

fn nearest(a: Vec2, b: Vec2, p: Vec2) -> Vec2 {
    let d = b - a;
    a + d * ((p - a).dot(d) / d.length_squared().max(1e-9)).clamp(0.0, 1.0)
}

/// One drawn piece and what moves it.
struct Drawn {
    part: usize,
    /// Half its size when it was whole.
    half: Vec3,
    proto: u32,
    a: f32,
}

/// Big Crush, and where it goes: the house's left wall, the line it walks on, the ridge.
struct Giant {
    skin: CreatureSkin,
    proto: u32,
    /// Drawn points: number in the skin and colour. Where two colours meet a point is there twice.
    paint: Vec<(usize, f32)>,
    path: [f32; 3],
    /// Seconds since it was called.
    since: Option<f32>,
}

impl Giant {
    fn pose(&self) -> Pose {
        visit(self.since.unwrap_or(0.0), self.path[0], self.path[1], self.path[2])
    }

    fn new(s: &mut Scene, path: [f32; 3]) -> Self {
        let first = visit(0.0, path[0], path[1], path[2]);
        let skin = CreatureSkin::new(&first.bones(|_| 0.0), first.heading, 0.055);
        // one colour a triangle: plate, crack, horn or glow
        let colours = [[0.105, 0.098, 0.075], [0.030, 0.026, 0.021], [0.40, 0.33, 0.23], [1.0, 0.30, 0.04]].map(packed);
        let mut paint = Vec::new();
        let mut known: HashMap<(u32, usize), u32> = HashMap::new();
        let mut indices = Vec::new();
        for t in skin.triangles() {
            let of = t.to_array().map(|i| skin.cover[i as usize]);
            let k = match of[0].0 {
                Hide::Plates => usize::from(of.iter().map(|c| c.1).sum::<f32>() > 1.6),
                Hide::Horn => 2,
                Hide::Glow => 3,
            };
            indices.extend(t.to_array().map(|i| {
                *known.entry((i, k)).or_insert_with(|| {
                    paint.push((i as usize, colours[k]));
                    paint.len() as u32 - 1
                })
            }));
        }
        let mut g = Self { skin, proto: s.protos.len() as u32, paint, path, since: None };
        let vertices = g.vertices(&first);
        s.protos.push(ScatterPrototype { lods: vec![ScatterLod { vertices, indices, min_px: 0.0 }], material: COLOURED, two_sided: false });
        g
    }

    /// The skin in a pose, about the place it stands on.
    fn vertices(&mut self, pose: &Pose) -> Vec<ScatterVertex> {
        let bones = pose.bones(|q| if self.since.is_some() { land(q.x, q.y) } else { 0.0 });
        let v = |(p, n): (Vec3, Vec3), c: f32| ScatterVertex { pos: car_side(p).to_array(), normal: car_side(n).to_array(), uv: [c, 0.0], aux: f32::from(Kind::Paint as u8) };
        let now = self.skin.follow(&bones, pose.heading);
        let mut out: Vec<_> = self.paint.iter().map(|&(i, c)| v((now[i].0 - pose.at, now[i].1), c)).collect();
        // two loose points keep room for raised arms in the size of the shape
        out.extend([-5.0, 17.0].map(|z| v((Vec3::Z * z, Vec3::Z), 0.0)));
        out
    }
}

pub struct Action {
    pub block: Block,
    pub first: usize,
    drawn: Vec<Drawn>,
    /// Shape of each piece of the car, and how many copies of it can be shown.
    car: HashMap<PartId, Vec<(u32, usize)>>,
    /// Meshes the car's shapes have now.
    skin: HashMap<u32, Arc<PartMesh>>,
    instances: Vec<ScatterInstance>,
    giant: Giant,
    site: Site,
    late: f32,
}

/// A free, level place beside a street: where, the way its front looks, and the street's line.
fn place(isla: &Isla, t: &Town, taken: &[Vec2]) -> Option<(Vec2, f32, Vec2)> {
    let mut best: Option<(f32, Vec2, f32, Vec2)> = None;
    for r in t.roads.iter().filter(|r| r.walk && r.limit_kmh > 0 && r.width > 4.0 && r.name != "Senda") {
        for w in r.line.windows(2) {
            let (long, along) = (w[0].distance(w[1]), (w[1] - w[0]).normalize_or_zero());
            for k in 1..(long / 8.0) as u32 {
                for side in [-1.0, 1.0] {
                    let on = w[0] + along * k as f32 * 8.0;
                    let away = along.perp() * side;
                    let p = on + away * (r.width * 0.5 + PLOT + 1.0);
                    let clear = |q: Vec2, by: f32| q.distance_squared(p) > by * by;
                    if !t.lots.iter().all(|l| clear(l.at, PLOT + l.size.max_element() * 0.5)) || !t.roads.iter().flat_map(|r| r.line.windows(2).map(move |v| (v, r.width))).all(|(v, wide)| clear(nearest(v[0], v[1], p), PLOT + wide * 0.5)) {
                        continue;
                    }
                    let h: Vec<f32> = (0..25).map(|i| Vec2::new((i % 5) as f32, (i / 5) as f32) * 0.5 - 1.0).map(|c| p + c * PLOT).chain([on, on + along * 25.0, on - along * 25.0]).map(|q| isla.height(q.x, q.y)).collect();
                    let (lo, hi) = h.iter().fold((f32::MAX, f32::MIN), |(a, b), &x| (a.min(x), b.max(x)));
                    // among neighbours, not out in the fields
                    let near = t.lots.iter().filter(|l| l.at.distance_squared(p) < 80.0 * 80.0).count();
                    let cost = hi - lo + 0.5 * 6usize.saturating_sub(near) as f32;
                    if lo > 2.0 && best.is_none_or(|b| cost < b.0) && taken.iter().all(|&q| clear(q, PLOT)) {
                        best = Some((cost, p, (-away).x.atan2((-away).y), on));
                    }
                }
            }
        }
    }
    best.map(|(cost, p, yaw, on)| {
        println!("the block is at {p:.0}, its ground {cost:.1} m uneven");
        (p, yaw, on)
    })
}

fn vertex(p: Vec3, n: Vec3, skin: Skin) -> (ScatterVertex, u32, f32) {
    let (material, a, uv, aux) = match skin {
        Skin::Own(m, a) => (m, a, [p.x, p.y], 0.0),
        Skin::Colour(c, k) => (COLOURED, 0.0, [packed(c), 0.0], f32::from(k as u8)),
    };
    (ScatterVertex { pos: p.to_array(), normal: n.to_array(), uv, aux }, material, a)
}

/// What is hidden in a whole house shows in a broken one.
fn inside(look: Look) -> Option<Skin> {
    match look {
        Look::Insulation => Some(Skin::Colour([0.62, 0.30, 0.33], Kind::Paint)),
        Look::Osb => Some(Skin::Colour([0.42, 0.29, 0.15], Kind::Paint)),
        _ => None,
    }
}

fn car_skin(p: &RenderPart) -> Skin {
    let c = [p.color[0], p.color[1], p.color[2]];
    match p.material {
        RenderMaterial::Glass | RenderMaterial::GlassCracked => Skin::Own(mat::GLASS, 0.0),
        RenderMaterial::Paint => Skin::Colour(c, Kind::Metal),
        RenderMaterial::Chrome => Skin::Colour([0.55, 0.55, 0.56], Kind::Metal),
        RenderMaterial::Lamp => Skin::Colour(c.map(|x| x.min(1.0)), Kind::Paint),
        _ => Skin::Colour(c.map(|x| x.max(0.02)), Kind::Paint),
    }
}

fn car_vertices(m: &PartMesh, skin: Skin) -> Vec<ScatterVertex> {
    m.positions.iter().zip(&m.normals).map(|(&p, &n)| vertex(p.into(), n.into(), skin).0).collect()
}

pub fn instance(m: Mat4, proto: u32, seed: u32, a: f32) -> ScatterInstance {
    let r = m.transpose().to_cols_array_2d();
    ScatterInstance { m: [r[0], r[1], r[2]], proto, seed, a, sat: 0.0 }
}

/// A box that turns the house's axes (Z up) into the island's.
fn upright() -> Mat4 {
    Mat4::from_rotation_x(-FRAC_PI_2)
}

impl Action {
    /// Finds a place for the block and adds its shapes to the scene.
    pub fn new(s: &mut Scene, isla: &Isla) -> Option<Self> {
        let taken: Vec<Vec2> = s.instances.iter().map(|i| Vec2::new(i.m[0][3], i.m[2][3])).collect();
        let (p, yaw, on) = place(isla, town(), &taken)?;
        let b = plan::house(&HouseBrief::new(HouseForm::Ranch));
        let house = breakable(&b, Detail::for_building(&b), &DressOptions { structure: true, furniture: true, yard: false, plants: false, grass: 0.0, age: 0.35 });
        let (lo, hi, _) = b.extent();
        let middle = car_side(Vec3::new((lo[0] + hi[0]) as f32, (lo[1] + hi[1]) as f32, 0.0) * 0.5);
        let high = (0..9).map(|i| p + (Vec2::new((i % 3) as f32, (i / 3) as f32) - 1.0) * 6.0).map(|q| isla.height(q.x, q.y)).fold(f32::MIN, f32::max);
        let roads = town().roads.iter().flat_map(|r| r.line.windows(2).map(move |w| (w[0], w[1], r.width * 0.5))).filter(|r| nearest(r.0, r.1, p).distance(p) < 400.0).collect();
        let site = SITE.get_or_init(|| Site { at: Vec3::new(p.x, high, p.y), turn: Quat::from_rotation_y(yaw), middle, roads }).clone();

        // the car waits on the street, a little to one side, and looks at the garage
        let home = |w: Vec3| house_side(site.turn.inverse() * (w - site.at) + site.middle);
        let on = home(Vec3::new(on.x, site.at.y, on.y)).truncate();
        let ground = Ground { shape: Some(land), ..Ground::around(&b) };
        let block = Block::new(house.frame.clone(), ground, VehicleArchetype::VanguardMuscle, on, Vec2::X);

        let first = s.instances.len();
        let before = s.protos.len();
        let drawn = pieces(s, &house);
        let (_, _, top) = b.extent();
        let giant = Giant::new(s, [lo[0] as f32, (lo[1] + hi[1]) as f32 * 0.5, top as f32]);
        let mut a = Self { block, first, drawn, giant, car: HashMap::new(), skin: HashMap::new(), instances: Vec::new(), site, late: 0.0 };
        for p in a.block.car.render_parts() {
            a.known(s, &p);
        }
        a.lay();
        println!("a house of {} parts, drawn as {} pieces of {} shapes, and a car", a.block.wreck.parts.len(), a.drawn.len(), s.protos.len() - before);
        s.instances.extend_from_slice(&a.instances);
        Some(a)
    }

    /// Gives a piece of the car a shape.
    fn known(&mut self, s: &mut Scene, p: &RenderPart) {
        let skin = car_skin(p);
        let material = vertex(Vec3::ZERO, Vec3::Y, skin).1;
        s.protos.push(ScatterPrototype { lods: vec![ScatterLod { vertices: car_vertices(&p.mesh, skin), indices: p.mesh.indices.clone(), min_px: 0.0 }], material, two_sided: true });
        let id = s.protos.len() as u32 - 1;
        self.car.entry(p.id).or_default().push((id, p.mesh.positions.len()));
        self.skin.insert(id, p.mesh.clone());
    }

    /// Works out where everything is drawn now.
    fn lay(&mut self) {
        let site = self.site.matrix();
        let w = &self.block.wreck;
        self.instances.clear();
        self.instances.extend(self.drawn.iter().map(|d| {
            let p = &w.parts[d.part];
            let m = if w.gone[d.part] { Mat4::ZERO } else { site * upright() * Mat4::from_rotation_translation(p.rotation, p.center) * Mat4::from_scale(p.half / d.half) };
            instance(m, d.proto, d.part as u32, d.a)
        }));
        let mut free = self.car.clone();
        for p in self.block.car.render_parts() {
            // what the car had no shape for when it was new is left out
            if let Some((id, _)) = free.get_mut(&p.id).and_then(|f| (!f.is_empty()).then(|| f.remove(0))) {
                self.instances.push(instance(site * p.model, id, 1, 0.0));
            }
        }
        for (id, _) in free.into_values().flatten() {
            self.instances.push(instance(Mat4::ZERO, id, 1, 0.0));
        }
        let on = if self.giant.since.is_some() { site * Mat4::from_translation(car_side(self.giant.pose().at)) } else { Mat4::ZERO };
        self.instances.push(instance(on, self.giant.proto, 1, 0.0));
    }

    /// Moves the block on by `dt` seconds and hands the renderer what changed. `shown` holds what
    /// the whole island draws.
    pub fn step(&mut self, dt: f32, drive: &VehicleInput, r: &Renderer, shown: &mut [ScatterInstance]) -> Res<()> {
        self.late += dt;
        let mut n = 0;
        while self.late >= STEP && n < MOST {
            if let Some(t) = &mut self.giant.since {
                *t += STEP;
                self.block.giant(self.giant.pose().bones(|q| land(q.x, q.y)));
            }
            self.block.step(drive);
            self.late -= STEP;
            n += 1;
        }
        self.late = self.late.min(STEP);
        if n == 0 {
            return Ok(());
        }
        // dents
        let mut free = self.car.clone();
        for p in self.block.car.render_parts() {
            let Some((id, long)) = free.get_mut(&p.id).and_then(|f| (!f.is_empty()).then(|| f.remove(0))) else { continue };
            if !Arc::ptr_eq(&self.skin[&id], &p.mesh) && p.mesh.positions.len() == long {
                r.reshape(id, &car_vertices(&p.mesh, car_skin(&p)))?;
                self.skin.insert(id, p.mesh);
            }
        }
        if self.giant.since.is_some() {
            let pose = self.giant.pose();
            r.reshape(self.giant.proto, &self.giant.vertices(&pose))?;
        }
        self.lay();
        shown[self.first..self.first + self.instances.len()].copy_from_slice(&self.instances);
        r.instances(self.first, &self.instances)
    }

    /// Middle of the house on the island.
    pub fn house(&self) -> Vec3 {
        self.site.at
    }

    /// Big Crush comes to the house, once.
    pub fn call(&mut self) {
        self.giant.since.get_or_insert(0.0);
    }

    /// Points the car at the house at a speed.
    pub fn aim(&mut self, speed: f32) {
        let car = &mut self.block.car;
        let way = (self.site.middle - car.pos).with_y(0.0).normalize_or(Vec3::Z);
        car.rot = Quat::from_rotation_y(way.x.atan2(way.z));
        car.vel = way * speed;
    }

    /// Where the car is and the way it looks, on the island.
    pub fn seat(&self) -> (Vec3, Vec3) {
        let car = &self.block.car;
        (self.site.out(car.pos), self.site.turn * (car.rot * Vec3::Z))
    }
}

/// Makes a shape of every piece of the house. Its place comes later.
fn pieces(s: &mut Scene, h: &Breakable) -> Vec<Drawn> {
    let (m, mover) = h.standing();
    let mut by: HashMap<(usize, u32, u32), (f32, ScatterLod)> = HashMap::new();
    let mut slot = vec![(u32::MAX, u32::MAX); m.positions.len()];
    for (t, &k) in m.triangles.iter().zip(&m.piece_of) {
        let (part, piece) = (mover[k as usize], &m.pieces[k as usize]);
        let Some(p) = h.frame.parts.get(part) else { continue };
        let Some(skin) = inside(piece.look).or_else(|| house_skin(piece.look, piece.color.to_array(), piece.seed)) else { continue };
        let (_, material, a) = vertex(Vec3::ZERO, Vec3::Y, skin);
        let to = &mut by.entry((part, material, a.to_bits())).or_insert_with(|| (a, ScatterLod { vertices: Vec::new(), indices: Vec::new(), min_px: 0.0 })).1;
        let back = p.rotation.inverse();
        for &i in t {
            let known = &mut slot[i as usize];
            if known.0 != k {
                let (q, n) = (m.positions[i as usize], m.normals[i as usize]);
                to.vertices.push(vertex(back * (q - p.center), back * n, skin).0);
                *known = (k, to.vertices.len() as u32 - 1);
            }
            to.indices.push(known.1);
        }
    }
    let mut by: Vec<_> = by.into_iter().collect();
    by.sort_unstable_by_key(|(k, _)| *k);
    // bricks and shingles of nearly one size and colour share eight shapes
    let mut known: HashMap<([i32; 3], u32, usize), (u32, Vec3)> = HashMap::new();
    by.into_iter()
        .map(|((part, material, _), (a, lod))| {
            let p = &h.frame.parts[part];
            let mut new = || {
                s.protos.push(ScatterPrototype { lods: vec![lod.clone()], material, two_sided: false });
                (s.protos.len() as u32 - 1, p.half)
            };
            let (proto, half) = if matches!(p.material, Material::Brick | Material::Shingle) {
                let c = lod.vertices[0].uv[0] as u32;
                // the two highest bits of red, green and blue
                let c = [10, 5, 0].iter().fold(0, |n, k| n * 4 + ((c >> k) & 31) / 8);
                *known.entry(((p.half * 60.0).round().as_ivec3().to_array(), c, part % 8)).or_insert_with(new)
            } else {
                new()
            };
            Drawn { part, half, proto, a }
        })
        .collect()
}
