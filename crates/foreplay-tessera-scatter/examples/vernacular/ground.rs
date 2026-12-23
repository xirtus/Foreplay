// SPDX-License-Identifier: MPL-2.0
//! Land, trees, plants and people round the hand-built buildings. The land comes from TerrainForge.

use bevy_math::{DVec2, DVec3, Vec3};
use foreplay_flora::hornbeam::{HornbeamLod, HornbeamSurface, grow_hornbeam};
use foreplay_ir::flora_recipe::FloraRecipe;
use foreplay_people::Motion;
use foreplay_persona::face_cast::{cast_member, cast_person};
use foreplay_polyamour::building_pieces::PieceMesh;
use foreplay_terrain::landform::{GameMap, MapConfig, MapPlace};
use foreplay_tessera_scatter::{ScatterInstance, ScatterLod, ScatterPrototype, ScatterVertex};
use std::cell::Cell;
use std::f64::consts::TAU;

use crate::house::Scene;
use crate::render::Res;

pub mod mat {
    pub const BRASS: u32 = 9;
    pub const CLAY: u32 = 10;
    pub const DARK: u32 = 13;
    pub const LEAF: u32 = 17;
    pub const GRASS: u32 = 18;
    pub const BARK: u32 = 26;
    pub const CLOTH: u32 = 34;
    pub const LOGS: u32 = 40;
    pub const BOARDS: u32 = 41;
    pub const DAUB: u32 = 42;
    pub const FIELDSTONE: u32 = 43;
    pub const GLASS: u32 = 44;
    pub const TEXTILE: u32 = 45;
    pub const PILE: u32 = 60;
    pub const FUZZ: u32 = 61;
    pub const ZELLIGE: u32 = 46;
    pub const EARTH_WALL: u32 = 47;
    pub const PLASTER: u32 = 48;
    pub const CEDAR: u32 = 49;
    pub const IRON: u32 = 50;
    pub const LAND: u32 = 51;
    pub const WATER: u32 = 52;
    pub const MARBLE: u32 = 53;
    pub const SANDSTONE: u32 = 54;
    pub const BRICKWORK: u32 = 55;
}

pub fn v3(x: f64, y: f64, z: f64) -> DVec3 {
    DVec3::new(x, y, z)
}

/// Small repeatable random numbers.
pub struct Rng(pub Cell<u32>);
impl Rng {
    pub fn next(&self) -> f64 {
        let x = self.0.get().wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
        self.0.set(x);
        let h = ((x >> ((x >> 28) + 4)) ^ x).wrapping_mul(277_803_737);
        f64::from((h >> 22) ^ h) / f64::from(u32::MAX)
    }
    pub fn span(&self, a: f64, b: f64) -> f64 {
        a + (b - a) * self.next()
    }
}

pub fn lod(m: &PieceMesh, min_px: f32) -> ScatterLod {
    ScatterLod {
        vertices: m.vertices.iter().map(|v| ScatterVertex { pos: v.pos, normal: v.normal, uv: v.uv, aux: v.edge }).collect(),
        indices: m.indices.clone(),
        min_px,
    }
}
pub fn proto(s: &mut Scene, lods: Vec<ScatterLod>, material: u32, two_sided: bool) -> u32 {
    s.protos.push(ScatterPrototype { lods, material, two_sided });
    (s.protos.len() - 1) as u32
}
pub fn put(s: &mut Scene, proto: u32, at: DVec3, yaw: f64, k: DVec3, seed: f64, a: f64) {
    let (n, c) = yaw.sin_cos();
    let row = |x: f64, y: f64, z: f64, t: f64| [x as f32, y as f32, z as f32, t as f32];
    s.instances.push(ScatterInstance {
        m: [row(c * k.x, 0.0, n * k.z, at.x), row(0.0, k.y, 0.0, at.y), row(-n * k.x, 0.0, c * k.z, at.z)],
        proto,
        seed: (seed * 4e9) as u32,
        a: a as f32,
        sat: 0.0,
    });
}

/// A piece of TerrainForge land, moved so that `site` (a point of the map) is at the origin with
/// height 0.
pub struct Land {
    pub map: GameMap,
    pub shift: DVec2,
    pub base: f64,
    pub size: f64,
}

impl Land {
    /// Grows `size` metres of land and picks the gentlest spot near the middle for a building
    /// `room` metres across.
    pub fn grow(place: MapPlace, seed: u64, size: f64, cells: u32, room: f64) -> Res<Self> {
        let map = MapConfig { seed, size_m: size as f32, cells, roads: 1, ..MapConfig::new(place) }.grow()?;
        let h = |x: f64, z: f64| f64::from(map.height(x as f32, z as f32));
        let mut best = (f64::MAX, DVec2::splat(size * 0.5));
        let step = 4.0;
        let mut z = size * 0.35;
        while z < size * 0.65 {
            let mut x = size * 0.35;
            while x < size * 0.65 {
                let (mut lo, mut hi) = (f64::MAX, f64::MIN);
                for i in 0..5 {
                    for j in 0..5 {
                        let y = h(x - room * 0.5 + room * f64::from(i) / 4.0, z - room * 0.5 + room * f64::from(j) / 4.0);
                        lo = lo.min(y);
                        hi = hi.max(y);
                    }
                }
                // gentle but not flat; prefer the middle a little
                let score = (hi - lo - room * 0.025).abs() + 0.004 * DVec2::new(x - size * 0.5, z - size * 0.5).length();
                if score < best.0 {
                    best = (score, DVec2::new(x, z));
                }
                x += step;
            }
            z += step;
        }
        let base = h(best.1.x, best.1.y);
        println!("land: site at {:.0}, {:.0}, {:.2} m of fall over the plot", best.1.x, best.1.y, best.0);
        Ok(Self { map, shift: best.1, base, size })
    }
    /// Height at a point round the site.
    pub fn h(&self, x: f64, z: f64) -> f64 {
        f64::from(self.map.height((x + self.shift.x) as f32, (z + self.shift.y) as f32)) - self.base
    }
    fn rock(&self, x: f64, z: f64) -> f64 {
        let (u, v) = (((x + self.shift.x) / self.size).clamp(0.0, 1.0), ((z + self.shift.y) / self.size).clamp(0.0, 1.0));
        f64::from(self.map.ground.rock.sample_bilinear_uv(u as f32, v as f32))
    }
    /// The land as one sheet, finer near `focus`; `a` picks the shader's kind of ground.
    pub fn sheet(&self, s: &mut Scene, focus: [f64; 2], half: f64, fine: f64, a: f64) {
        let n = 700;
        let line = |f: f64| -> Vec<f64> {
            let k = (half * 2.0 / fine).ln().max(1.0) * 0.86;
            (0..=n).map(|i| { let t = 2.0 * f64::from(i) / f64::from(n) - 1.0; f + half * 1.2 * (k * t).sinh() / k.sinh() }).collect()
        };
        let (xs, zs) = (line(focus[0]), line(focus[1]));
        let lim = self.size * 0.5 - 1.0;
        let clampx = |x: f64| x.clamp(-self.shift.x + 1.0, -self.shift.x + self.size - 1.0);
        let clampz = |z: f64| z.clamp(-self.shift.y + 1.0, -self.shift.y + self.size - 1.0);
        let _ = lim;
        let mut v = Vec::new();
        let mut idx = Vec::new();
        for &z in &zs {
            for &x in &xs {
                let (x, z) = (clampx(x), clampz(z));
                let e = 0.12;
                let y = self.h(x, z);
                let nr = v3(self.h(x - e, z) - self.h(x + e, z), 2.0 * e, self.h(x, z - e) - self.h(x, z + e)).normalize();
                v.push(ScatterVertex { pos: [x as f32, y as f32, z as f32], normal: nr.as_vec3().to_array(), uv: [x as f32, z as f32], aux: self.rock(x, z) as f32 });
            }
        }
        let w = n as u32 + 1;
        for j in 0..n as u32 {
            for i in 0..n as u32 {
                let q = j * w + i;
                idx.extend([q, q + w, q + 1, q + 1, q + w, q + w + 1]);
            }
        }
        let p = proto(s, vec![ScatterLod { vertices: v, indices: idx, min_px: 0.0 }], mat::LAND, false);
        put(s, p, DVec3::ZERO, 0.0, DVec3::ONE, 0.5, a);
    }
}

/// Hornbeams grown by Flora: two kinds, as (bark, leaves) prototypes.
pub fn hornbeams(s: &mut Scene, seeds: &[u64], height: f32) -> Res<Vec<[u32; 2]>> {
    let mut kinds = Vec::new();
    for &seed in seeds {
        let tree = grow_hornbeam(&FloraRecipe { height_m: height, crown_radius_m: height * 0.38, wind: [0.2, 0.0, 0.1], ..FloraRecipe::hornbeam(seed) })?;
        let wood = tree.mesh(HornbeamLod::Far);
        let mut map = std::collections::HashMap::new();
        let (mut vs, mut ix) = (Vec::new(), Vec::new());
        for t in wood.indices.chunks_exact(3) {
            if t.iter().any(|&i| wood.vertices[i as usize].surface == HornbeamSurface::Lamina) {
                continue;
            }
            for &i in t {
                ix.push(*map.entry(i).or_insert_with(|| {
                    let v = &wood.vertices[i as usize];
                    vs.push(ScatterVertex { pos: v.position, normal: v.normal, uv: v.uv, aux: 0.0 });
                    vs.len() as u32 - 1
                }));
            }
        }
        let bark = proto(s, vec![ScatterLod { vertices: vs, indices: ix, min_px: 0.0 }], mat::BARK, false);
        let own = |i: u32| {
            let mut h = i.wrapping_mul(0x9e37_79b9) ^ 0x85eb_ca6b;
            h ^= h >> 15;
            h = h.wrapping_mul(0x2c1b_3c6d);
            (h >> 8) as f32 / 16_777_216.0
        };
        let leaves = |every: usize, grow: f32| {
            let (mut vs, mut ix) = (Vec::new(), Vec::new());
            for (i, l) in tree.leaves.iter().enumerate().filter(|(i, _)| own(*i as u32 * 7 + 1) * every as f32 <= 1.0) {
                let across = l.axis.cross(l.normal).normalize_or(Vec3::X);
                let (len, w) = (l.length_m * grow, l.width_m * grow * 0.5);
                let n = vs.len() as u32;
                let round = (l.base - Vec3::Y * height * 0.48).normalize_or(Vec3::Y);
                let up = if l.normal.dot(round) < 0.0 { -l.normal } else { l.normal };
                let nrm = (up * 0.7 + round * 0.6 + Vec3::Y * 0.15).normalize();
                let tone = own(i as u32 + 9);
                for (p, uv) in [(l.base, [0.5, 0.0]), (l.base + l.axis * len * 0.42 + across * w + up * len * 0.05, [1.0, 0.4]), (l.base + l.axis * len, [0.5, 1.0]), (l.base + l.axis * len * 0.42 - across * w + up * len * 0.05, [0.0, 0.4])] {
                    vs.push(ScatterVertex { pos: p.to_array(), normal: nrm.to_array(), uv, aux: tone });
                }
                ix.extend([n, n + 1, n + 2, n, n + 2, n + 3]);
            }
            (vs, ix)
        };
        let sets = [(1usize, 1.4f32, 300.0f32), (3, 2.2, 90.0), (8, 3.4, 0.0)].map(|(every, grow, min_px)| {
            let (vertices, indices) = leaves(every, grow);
            ScatterLod { vertices, indices, min_px }
        });
        let leaf = proto(s, sets.to_vec(), mat::LEAF, true);
        println!("hornbeam {seed}: {} leaves", tree.leaves.len());
        kinds.push([bark, leaf]);
    }
    Ok(kinds)
}

/// A wood round the origin: trees on the land, none within `clear` of the site or in front of
/// the camera's line of sight.
pub fn wood(s: &mut Scene, land: &Land, kinds: &[[u32; 2]], n: usize, radius: f64, clear: &dyn Fn(f64, f64) -> bool, seed: u32) {
    let r = Rng(Cell::new(seed));
    let mut placed: Vec<DVec2> = Vec::new();
    let mut tries = 0;
    while placed.len() < n && tries < n * 40 {
        tries += 1;
        let a = r.span(0.0, TAU);
        let d = radius * r.next().sqrt();
        let p = DVec2::new(a.cos() * d, a.sin() * d);
        if !clear(p.x, p.y) || placed.iter().any(|q| q.distance(p) < 3.2) || land.rock(p.x, p.y) > 0.5 {
            continue;
        }
        placed.push(p);
        let k = kinds[placed.len() % kinds.len()];
        let sc = r.span(0.75, 1.3);
        for id in k {
            put(s, id, v3(p.x, land.h(p.x, p.y) - 0.1, p.y), r.span(0.0, TAU), DVec3::splat(sc), r.next(), 0.0);
        }
    }
}

/// Grass and fern tufts lying on the land, thinned where `keep` says no.
pub fn undergrowth(s: &mut Scene, land: &Land, eye: [f64; 2], far: f64, keep: &dyn Fn(f64, f64) -> bool) {
    let r = Rng(Cell::new(5));
    let tuft: Vec<u32> = (0..3)
        .map(|_| {
            let blades = |n: usize, w: f64| {
                let (mut v, mut idx) = (Vec::new(), Vec::new());
                for _ in 0..n {
                    let (x, z, a) = (r.span(-0.55, 0.55), r.span(-0.55, 0.55), r.span(0.0, TAU));
                    let h = r.span(0.08, 0.30);
                    let (d, lean) = (v3(a.cos(), 0.0, a.sin()), r.span(0.1, 0.8) * h);
                    let up = v3(d.z, 0.0, -d.x);
                    let b = v.len() as u32;
                    for (p, t) in [(d * -w, 0.0), (d * w, 0.0), (up * lean + DVec3::Y * h, 1.0)] {
                        let q = v3(x, -0.01, z) + p;
                        v.push(ScatterVertex { pos: q.as_vec3().to_array(), normal: (DVec3::Y + up * 0.35).normalize().as_vec3().to_array(), uv: [t, 0.0], aux: t as f32 });
                    }
                    idx.extend([b, b + 1, b + 2]);
                }
                (v, idx)
            };
            let l = [(500, 0.006, 120.0), (150, 0.014, 0.0)].map(|(n, w, px)| { let (vertices, indices) = blades(n, w); ScatterLod { vertices, indices, min_px: px } });
            proto(s, l.into(), mat::GRASS, true)
        })
        .collect();
    let n = far.ceil() as i32;
    for i in -n..=n {
        for j in -n..=n {
            let (x, z) = (eye[0].floor() + f64::from(i) + r.span(-0.4, 0.4), eye[1].floor() + f64::from(j) + r.span(-0.4, 0.4));
            let l = DVec2::new(x - eye[0], z - eye[1]).length();
            if l < 1.0 || l > far || !keep(x, z) || land.rock(x, z) > 0.4 || r.next() < 0.35 {
                continue;
            }
            let y = land.h(x, z);
            put(s, tuft[(r.next() * 2.99) as usize], v3(x, y, z), r.span(0.0, TAU), DVec3::splat(r.span(0.6, 1.3)), r.next(), 1.0);
        }
    }
}

/// Finished people standing at the given spots.
pub fn crowd(s: &mut Scene, at: &[(DVec3, f64)], names: &[&str]) -> Res<()> {
    let mut kinds = Vec::new();
    for (k, name) in names.iter().enumerate() {
        let p = cast_person(cast_member(name).ok_or("no such person")?)?;
        let fit = p.outfit;
        let mut pose = Motion::Idle.pose(&p.anatomy, Motion::Idle.period() * k as f32 / 6.0);
        pose.rotate("cervical_5", [1.0, 0.0, 0.0], -8.0);
        let mut skin = p.pose(&pose)?;
        let low = skin.iter().map(|v| v[1]).fold(f32::MAX, f32::min);
        skin.iter_mut().for_each(|v| v[1] -= low);
        let mesh = p.mesh(&skin);
        let code = |c: [f32; 3]| -> f32 {
            let off = |q: [f32; 3]| (0..3).map(|k| (c[k] - q[k]).abs()).sum::<f32>();
            [(0.0, p.skin_albedo()), (1.0, fit.hair_color), (2.0, fit.top), (3.0, fit.bottom), (4.0, fit.shoes)].into_iter().min_by(|a, b| off(a.1).total_cmp(&off(b.1))).map_or(0.0, |x| x.0)
        };
        let of: Vec<f32> = mesh.colors.iter().map(|&c| code(c)).collect();
        let (mut vertices, mut indices) = (Vec::new(), Vec::new());
        for t in mesh.indices.chunks_exact(3) {
            let cover = t.iter().map(|&i| of[i as usize]).fold(0.0f32, f32::max);
            for &i in t {
                indices.push(vertices.len() as u32);
                vertices.push(ScatterVertex { pos: mesh.positions[i as usize], normal: mesh.normals[i as usize], uv: [0.0; 2], aux: cover });
            }
        }
        kinds.push(proto(s, vec![ScatterLod { vertices, indices, min_px: 0.0 }], mat::CLOTH, true));
    }
    for (i, (p, yaw)) in at.iter().enumerate() {
        put(s, kinds[i % kinds.len()], *p, *yaw, DVec3::ONE, (i as f64 * 0.137).fract(), 0.0);
    }
    Ok(())
}
