// SPDX-License-Identifier: MPL-2.0
//! Whole buildings as a handful of meshes, so that a district can have hundreds of them.
//!
//! A kit is the light form of a building: its pieces joined by material, with coarser levels for
//! farther away. The building itself stays the piece-by-piece model it was made from.

use std::collections::{HashMap, HashSet};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use bevy_math::{DVec2, DVec3, UVec3, Vec3, Vec3Swizzles};
use foreplay_homestead::look::Look;
use foreplay_homestead::mesh::HouseMesh;
use foreplay_polyamour::building_model::{BuildingModel, Stuff};
use foreplay_tessera_scatter::{ScatterLod, ScatterPrototype, ScatterVertex};

use crate::city::mat;
use crate::house::Scene;

/// Material that takes its colour from the vertices: `uv.x` holds it, `aux` says what it covers.
pub const COLOURED: u32 = 48;

/// What a [`COLOURED`] surface is, as the shader counts them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Paint,
    Brick,
    Shingles,
    Plants,
    Ground,
    Metal,
    /// Plaster that has windows in it where it looks to the yard.
    Rear,
    /// Old plaster of a side wall that a neighbour once hid. 7 and 8 mean wrecked in the shader.
    Side = 9,
    /// Lime on old rubble and earth, washed over many times.
    Lime = 10,
}

/// How a piece is drawn.
#[derive(Clone, Copy, Debug)]
pub enum Skin {
    /// A material of the shader and its tint.
    Own(u32, f32),
    Colour([f32; 3], Kind),
}

/// Colour as one number that survives interpolation: five bits a channel, square root scale.
pub fn packed(c: [f32; 3]) -> f32 {
    c.iter().fold(0.0, |n, &x| n * 32.0 + (x.clamp(0.0, 1.0).sqrt() * 31.0).round())
}

/// What stays smooth when a house gives up detail.
const SMOOTH: Option<(Kind, f32)> = Some((Kind::Lime, 0.008));

#[derive(Clone, Debug, Default)]
struct Joined {
    vertices: Vec<ScatterVertex>,
    indices: Vec<u32>,
}

/// Direction a normal looks in, one of six, so that edges stay sharp.
fn facing(n: [f32; 3]) -> u8 {
    let a = n.map(f32::abs);
    let k = if a[0] >= a[1] && a[0] >= a[2] { 0 } else if a[1] >= a[2] { 1 } else { 2 };
    k * 2 + u8::from(n[k as usize] < 0.0)
}

impl Joined {
    /// Joins vertices that share a cell of `size` metres and drops what shrinks to nothing.
    fn coarser(&self, size: f32) -> Self {
        self.coarser_but(size, None)
    }

    /// The same, with cells no larger than `least` for one kind of surface: a wide bent wall would
    /// go up and down in steps as deep as a cell, and each step draws a black line in low sun.
    fn coarser_but(&self, size: f32, least: Option<(Kind, f32)>) -> Self {
        let fine = |v: &ScatterVertex| least.is_some_and(|(k, _)| v.aux == f32::from(k as u8));
        let cell = |v: &ScatterVertex| { let s = least.filter(|_| fine(v)).map_or(size, |l| l.1.min(size)); v.pos.map(|x| (x / s).round() as i32) };
        // each axis on its own: the edges of two boards that overlap stay at one height even where one
        // lies in front of the other, else light shows between them
        let mut spot: [HashMap<(i32, bool), f32>; 3] = Default::default();
        let mut known: HashMap<([i32; 3], u8, u32), u32> = HashMap::new();
        let mut out = Self::default();
        let to: Vec<u32> = self
            .vertices
            .iter()
            .map(|v| {
                let c = cell(v);
                let pos = [0, 1, 2].map(|k| *spot[k].entry((c[k], fine(v))).or_insert(v.pos[k]));
                *known.entry((c, facing(v.normal), v.uv[0].to_bits() ^ v.aux.to_bits().rotate_left(9))).or_insert_with(|| {
                    out.vertices.push(ScatterVertex { pos, ..*v });
                    out.vertices.len() as u32 - 1
                })
            })
            .collect();
        // layers that fall together are one
        let mut laid = HashSet::new();
        for t in self.indices.chunks_exact(3) {
            let mut c = [t[0], t[1], t[2]].map(|i| cell(&self.vertices[i as usize]));
            c.sort_unstable();
            if c[0] != c[1] && c[1] != c[2] && laid.insert((c, facing(self.vertices[t[0] as usize].normal), fine(&self.vertices[t[0] as usize]))) {
                out.indices.extend(t.iter().map(|&i| to[i as usize]));
            }
        }
        out.tidy();
        out
    }

    /// Drops vertices that no triangle uses.
    fn tidy(&mut self) {
        let mut to = vec![u32::MAX; self.vertices.len()];
        let mut vertices = Vec::new();
        for i in &mut self.indices {
            let k = &mut to[*i as usize];
            if *k == u32::MAX {
                *k = vertices.len() as u32;
                vertices.push(self.vertices[*i as usize]);
            }
            *i = *k;
        }
        self.vertices = vertices;
    }

    fn add(&mut self, o: &Self) {
        let n = self.vertices.len() as u32;
        self.vertices.extend_from_slice(&o.vertices);
        self.indices.extend(o.indices.iter().map(|i| i + n));
    }
}

/// A building ready to be put up many times. It stands on `y = 0`, its front looks towards +z and
/// ends at `z = 0`, its middle is at `x = 0`.
#[derive(Clone, Debug)]
pub struct Kit {
    parts: Vec<(u32, f32)>,
    pub width: f64,
    pub depth: f64,
    pub floors: u8,
    /// How far its walls go into the ground by themselves.
    pub roots: f64,
    pub triangles: usize,
}

/// A kit that no scene knows yet, so that several can be made at once.
#[derive(Debug)]
pub struct Loose {
    parts: Vec<(u32, f32, Vec<ScatterLod>)>,
    width: f64,
    depth: f64,
    pub floors: u8,
    roots: f64,
}

impl Loose {
    pub fn roots(self, roots: f64) -> Self {
        Self { roots, ..self }
    }

    pub fn floors(self, floors: usize) -> Self {
        Self { floors: floors.clamp(1, 200) as u8, ..self }
    }

    pub fn add_to(self, s: &mut Scene) -> Kit {
        let triangles = self.parts.iter().map(|p| p.2[0].indices.len() / 3).sum();
        let parts = self
            .parts
            .into_iter()
            .map(|(material, a, lods)| {
                s.protos.push(ScatterPrototype { lods, material, two_sided: true });
                (s.protos.len() as u32 - 1, a)
            })
            .collect();
        Kit { parts, width: self.width, depth: self.depth, floors: self.floors, roots: self.roots, triangles }
    }
}

/// Makes kits on all cores and adds them to the scene in order.
pub fn make(s: &mut Scene, jobs: &[Job]) -> Result<Vec<Kit>, String> {
    let next = AtomicUsize::new(0);
    let done: Mutex<Vec<(usize, Result<Loose, String>)>> = Mutex::default();
    std::thread::scope(|t| {
        for _ in 0..std::thread::available_parallelism().map_or(4, usize::from) {
            t.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(job) = jobs.get(i) else { break };
                    let made = job();
                    done.lock().expect("no job panics while it holds the list").push((i, made));
                }
            });
        }
    });
    let mut done = done.into_inner().map_err(|e| e.to_string())?;
    done.sort_by_key(|d| d.0);
    done.into_iter().map(|(_, k)| Ok(k?.add_to(s))).collect()
}

/// Something that makes one kit.
pub type Job = Box<dyn Fn() -> Result<Loose, String> + Send + Sync>;

/// Joined pieces by material and tint.
#[derive(Default)]
struct Pile(HashMap<(u32, u32), Joined>);

impl Pile {
    fn part(&mut self, skin: Skin) -> (&mut Joined, Option<[f32; 2]>) {
        let (key, paint) = match skin {
            Skin::Own(m, a) => ((m, ((a * 50.0).round() / 50.0).to_bits()), None),
            Skin::Colour(c, k) => ((COLOURED, 0), Some([packed(c), f32::from(k as u8)])),
        };
        (self.0.entry(key).or_default(), paint)
    }

    /// Leaves out what the open air does not reach: rooms, floors, frames inside walls. The air
    /// comes from the sides and from above, through cubes no smaller than a quarter of a metre,
    /// and stops at glass.
    fn outside_only(&mut self) {
        let (mut lo, mut hi) = (Vec3::MAX, Vec3::MIN);
        for v in self.0.values().flat_map(|j| &j.vertices) {
            (lo, hi) = (lo.min(Vec3::from(v.pos)), hi.max(Vec3::from(v.pos)));
        }
        if lo.x > hi.x {
            return;
        }
        let size = ((hi - lo).max_element() / 420.0).max(0.25);
        let n = ((hi - lo) / size).as_uvec3() + UVec3::splat(3);
        let at = |p: Vec3| ((p - lo) / size).as_uvec3() + UVec3::ONE;
        let id = |c: UVec3| ((c.z * n.y + c.y) * n.x + c.x) as usize;
        // points on a triangle closer together than a cube is wide
        let points = |j: &Joined, t: &[u32], f: &mut dyn FnMut(UVec3)| {
            let [a, b, c] = [t[0], t[1], t[2]].map(|i| Vec3::from(j.vertices[i as usize].pos));
            let k = ((b - a).length().max((c - a).length()).max((c - b).length()) / (size * 0.6)).ceil().max(1.0) as u32;
            for i in 0..=k {
                for l in 0..=k - i {
                    f(at(a + (b - a) * (i as f32 / k as f32) + (c - a) * (l as f32 / k as f32)));
                }
            }
        };
        // 0 free, 1 solid, 2 open air
        let mut cubes = vec![0u8; (n.x * n.y * n.z) as usize];
        for j in self.0.values() {
            for t in j.indices.chunks_exact(3) {
                points(j, t, &mut |c| cubes[id(c)] = 1);
            }
        }
        let mut todo = vec![UVec3::new(0, n.y - 1, 0)];
        cubes[id(todo[0])] = 2;
        while let Some(c) = todo.pop() {
            for axis in 0..3 {
                for up in [false, true] {
                    let mut q = c;
                    if up { q[axis] += 1 } else { q[axis] = q[axis].wrapping_sub(1) }
                    if q.cmplt(n).all() && cubes[id(q)] == 0 {
                        cubes[id(q)] = 2;
                        todo.push(q);
                    }
                }
            }
        }
        let open = |c: UVec3| (0..3).any(|a| cubes[id(c) + [1, n.x as usize, (n.x * n.y) as usize][a]] == 2 || cubes[id(c) - [1, n.x as usize, (n.x * n.y) as usize][a]] == 2);
        for j in self.0.values_mut() {
            let mut keep = Vec::with_capacity(j.indices.len());
            for t in j.indices.chunks_exact(3) {
                let mut seen = false;
                points(j, t, &mut |c| seen |= open(c));
                if seen {
                    keep.extend_from_slice(t);
                }
            }
            j.indices = keep;
            j.tidy();
        }
    }

    /// `at` goes to the origin; detail is given up until `most` triangles are left.
    fn kit(mut self, most: usize, at: Vec3, width: f64, depth: f64) -> Loose {
        self.outside_only();
        let mut finest = 0.03;
        let count = |p: &Self| p.0.values().map(|j| j.indices.len() / 3).sum::<usize>();
        for cell in [0.03, 0.04, 0.055, 0.075, 0.10, 0.14, 0.19] {
            if count(&self) <= most {
                break;
            }
            self.0.values_mut().for_each(|j| *j = j.coarser_but(cell, SMOOTH));
            finest = cell;
        }
        let mut parts: Vec<_> = self.0.into_iter().filter(|(_, j)| !j.indices.is_empty()).collect();
        parts.sort_by_key(|p| p.0);
        let ids: Vec<_> = parts
            .into_iter()
            .map(|((material, a), mut j)| {
                let (mut lo, mut hi) = (Vec3::MAX, Vec3::MIN);
                for v in &mut j.vertices {
                    let p = Vec3::from(v.pos) - at;
                    (lo, hi) = (lo.min(p), hi.max(p));
                    v.pos = p.to_array();
                }
                let size = (hi - lo).length();
                // a level is good while its cells stay near one pixel
                let px = |cell: f32| 1.2 * size / cell;
                let cells: Vec<f32> = [0.07f32, 0.22, 0.7, 2.0].into_iter().filter(|c| *c > finest * 2.2).collect();
                let mut lods = Vec::new();
                let mut fine = j;
                for (i, &c) in cells.iter().enumerate() {
                    let next = fine.coarser(c);
                    lods.push(ScatterLod { vertices: fine.vertices, indices: fine.indices, min_px: px(c) });
                    fine = next;
                    if fine.indices.len() < 36 || i + 1 == cells.len() {
                        break;
                    }
                }
                if !fine.indices.is_empty() {
                    lods.push(ScatterLod { vertices: fine.vertices, indices: fine.indices, min_px: 0.0 });
                }
                lods.last_mut().expect("one level at least").min_px = 0.0;
                (material, f32::from_bits(a), lods)
            })
            .collect();
        Loose { parts: ids, width, depth, floors: 1, roots: 0.0 }
    }
}

impl Loose {
    /// From a model whose front looks towards +z. `finest` is the size of detail kept, in metres.
    pub fn of_model(m: &BuildingModel, finest: f32, most: usize, skin: &dyn Fn(Stuff, f32) -> Skin) -> Self {
        let m = m.in_the_world();
        let mut pile = Pile::default();
        for p in &m.pieces {
            let shape = &m.shapes[p.shape as usize];
            let Some(l) = shape.lods.last() else { continue };
            let (to, paint) = pile.part(skin(shape.stuff, p.tint));
            let r = p.m;
            let (rear, side) = (f32::from(Kind::Rear as u8), f32::from(Kind::Side as u8));
            let turn = |v: [f32; 3], w: f32| [0, 1, 2].map(|k| r[k][0] * v[0] + r[k][1] * v[1] + r[k][2] * v[2] + r[k][3] * w);
            // normals shrink where the piece is stretched
            let grow = [0, 1, 2].map(|k| (r[0][k].powi(2) + r[1][k].powi(2) + r[2][k].powi(2)).max(1e-12));
            let mut one = Joined {
                vertices: l
                    .mesh
                    .vertices
                    .iter()
                    .map(|v| {
                        let n = Vec3::from(turn([0, 1, 2].map(|k| v.normal[k] / grow[k]), 0.0)).normalize_or(Vec3::Y);
                        let (uv, aux) = paint.map_or((v.uv, v.edge), |c| ([c[0], 0.0], if c[1] != rear || n.z < -0.7 { c[1] } else if n.x.abs() > 0.7 { side } else { 0.0 }));
                        ScatterVertex { pos: turn(v.pos, 1.0), normal: n.to_array(), uv, aux }
                    })
                    .collect(),
                indices: l.mesh.indices.clone(),
            };
            if finest > 0.0 {
                one = one.coarser_but(finest, SMOOTH);
            }
            to.add(&one);
        }
        let (lo, hi) = m.bounds().unwrap_or_default();
        let at = DVec3::new((lo.x + hi.x) * 0.5, 0.0, hi.z);
        let floors = if m.storeys.is_empty() { ((hi.y - lo.y) / 3.6) as usize } else { m.storeys.len() };
        Self { floors: floors.clamp(1, 200) as u8, ..pile.kit(most, at.as_vec3(), hi.x - lo.x, hi.z - lo.z) }
    }

    /// From pieces laid straight into a scene of their own; the house stands from `x0` on and is
    /// `width` wide.
    pub fn of_scene(o: &Scene, x0: f64, width: f64, finest: f32, most: usize, skin: &dyn Fn(u32, f32) -> Skin) -> Self {
        let mut pile = Pile::default();
        let (mut lo, mut hi) = (Vec3::MAX, Vec3::MIN);
        for i in &o.instances {
            let shape = &o.protos[i.proto as usize];
            let Some(l) = shape.lods.last() else { continue };
            let (to, paint) = pile.part(skin(shape.material, i.a));
            let r = i.m;
            let turn = |v: [f32; 3], w: f32| [0, 1, 2].map(|k| r[k][0] * v[0] + r[k][1] * v[1] + r[k][2] * v[2] + r[k][3] * w);
            let vertices = l
                .vertices
                .iter()
                .map(|v| {
                    let p = turn(v.pos, 1.0);
                    (lo, hi) = (lo.min(p.into()), hi.max(p.into()));
                    let n = Vec3::from(turn(v.normal, 0.0)).normalize_or(Vec3::Y);
                    let (uv, aux) = paint.map_or((v.uv, v.aux), |c| ([c[0], 0.0], c[1]));
                    ScatterVertex { pos: p, normal: n.to_array(), uv, aux }
                })
                .collect();
            to.add(&Joined { vertices, indices: l.indices.clone() }.coarser(finest));
        }
        pile.kit(most, Vec3::new((x0 + width * 0.5) as f32, 0.0, hi.z), width, f64::from(hi.z - lo.z))
    }

    /// From a dressed house: Z up, its front looks towards -Y. `clay` is the colour of its bricks.
    pub fn of_house(m: &HouseMesh, lo: DVec2, hi: DVec2, finest: f32, most: usize, clay: [f32; 3]) -> Self {
        let mut pile = Pile::default();
        let mut slot = vec![(u32::MAX, u32::MAX); m.positions.len()];
        for (t, &p) in m.triangles.iter().zip(&m.piece_of) {
            let piece = &m.pieces[p as usize];
            let Some(skin) = house_skin(piece.look, piece.color.to_array(), piece.seed) else { continue };
            let c = t.map(|i| m.positions[i as usize]);
            // the joints of a brick wall take its colour from afar
            let skin = if piece.look == Look::Concrete && c.iter().all(|p| p.z > 0.9) { Skin::Colour(clay, Kind::Brick) } else { skin };
            let skin = match skin {
                Skin::Colour(c, Kind::Brick) => Skin::Colour((Vec3::from(c) * 0.4 + Vec3::from(clay) * 0.6).to_array(), Kind::Brick),
                own => own,
            };
            // of a brick only what can be a face of the wall: the joints are too fine to see into
            if piece.look == Look::Brick && (c[1] - c[0]).cross(c[2] - c[0]).normalize_or_zero().xy().abs().max_element() < 0.9 {
                continue;
            }
            let (to, paint) = pile.part(skin);
            for &i in t {
                let known = &mut slot[i as usize];
                if known.0 != p {
                    let (q, n, l) = (m.positions[i as usize], m.normals[i as usize], m.local[i as usize]);
                    let (uv, aux) = paint.map_or(([l.x, l.z], 0.0), |c| ([c[0], 0.0], c[1]));
                    to.vertices.push(ScatterVertex { pos: [q.x, q.z, -q.y], normal: [n.x, n.z, -n.y], uv, aux });
                    *known = (p, to.vertices.len() as u32 - 1);
                }
                to.indices.push(known.1);
            }
        }
        if finest > 0.0 {
            pile.0.values_mut().for_each(|j| *j = j.coarser(finest));
        }
        pile.kit(most, DVec3::new((lo.x + hi.x) * 0.5, 0.0, -lo.y).as_vec3(), hi.x - lo.x, hi.y - lo.y)
    }

}

impl Kit {
    pub fn put(&self, s: &mut Scene, at: DVec3, yaw: f64) {
        for &(id, a) in &self.parts {
            s.put(id, at, yaw, DVec3::ONE, a);
        }
    }
}

/// A block one metre each way, its bottom on the ground, in one colour: what a house stands on
/// where the ground falls away.
pub fn foot(s: &mut Scene, c: [f32; 3], kind: Kind) -> u32 {
    let mut b = foreplay_polyamour::building_trim::soft_box(DVec3::new(-0.5, 0.0, -0.5), DVec3::new(0.5, 1.0, 0.5), 0.002);
    for v in &mut b.vertices {
        (v.uv, v.edge) = ([packed(c), 0.0], f32::from(kind as u8));
    }
    s.proto(&b, COLOURED)
}

/// How the materials of a whole house look from the street; `None` for what lies out of sight.
pub fn house_skin(look: Look, c: [f32; 3], seed: u32) -> Option<Skin> {
    use Kind::{Brick, Ground, Metal, Paint, Plants, Shingles};
    let own = (seed.wrapping_mul(2_654_435_761) >> 24) as f32 / 255.0;
    let vary = |c: [f32; 3], by: f32| c.map(|x| x * (1.0 - by + 2.0 * by * own));
    let or = |d: [f32; 3]| if c.iter().sum::<f32>() > 0.02 { c } else { d };
    Some(match look {
        Look::Glass | Look::Mirror => Skin::Own(mat::GLASS, 0.0),
        Look::Insulation | Look::Osb | Look::Ground | Look::Soil => return None,
        Look::Brick => Skin::Colour(vary(or([0.30, 0.105, 0.065]), 0.25), Brick),
        Look::Shingle => Skin::Colour(vary(or([0.10, 0.095, 0.09]), 0.2), Shingles),
        Look::Slate => Skin::Colour(vary(or([0.085, 0.09, 0.105]), 0.25), Shingles),
        Look::Lawn => Skin::Colour([0.065, 0.115, 0.028], Ground),
        Look::Leaf => Skin::Colour(vary(or([0.045, 0.095, 0.022]), 0.3), Plants),
        Look::Bed => Skin::Colour([0.075, 0.050, 0.032], Ground),
        Look::Concrete => Skin::Colour(or([0.42, 0.40, 0.37]), Ground),
        Look::Asphalt => Skin::Colour([0.055, 0.055, 0.058], Ground),
        Look::Stone => Skin::Colour(vary(or([0.36, 0.34, 0.30]), 0.15), Paint),
        Look::Steel | Look::Chrome => Skin::Colour(or([0.45, 0.45, 0.46]), Metal),
        Look::Brass => Skin::Colour([0.45, 0.30, 0.11], Metal),
        Look::BlackMetal => Skin::Colour([0.02, 0.02, 0.022], Metal),
        Look::Wood | Look::Varnish | Look::Floorboard => Skin::Colour(vary(or([0.30, 0.19, 0.10]), 0.15), Paint),
        _ => Skin::Colour(or([0.62, 0.60, 0.56]), Paint),
    })
}
