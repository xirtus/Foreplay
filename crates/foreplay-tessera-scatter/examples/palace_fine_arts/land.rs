// SPDX-License-Identifier: MPL-2.0
//! The lagoon and its banks, lawns, paths and planting beds, and the trees and shrubs on them.
//!
//! The western shore runs close round the rotunda and into a bay before each colonnade, the
//! eastern bank is irregular with a path and a lawn (National Register nomination). The outline is
//! drawn here from that description and from the photographs, est. to 5 m. Trees are grown by Flora.

use bevy_math::{DMat3, DVec2, DVec3, Vec3};
use foreplay_flora::grow::{Leaf, TreeModel, grow};
use foreplay_flora::species::{BIRCH, Crown, FERN, FIR, HAZEL, LeafShape, OAK, REDWOOD, Species};
use foreplay_polyamour::fair_palace_of_fine_arts::ColonnadeSpec;
use foreplay_tessera_scatter::{ScatterInstance, ScatterLod, ScatterPrototype, ScatterVertex};
use foreplay_terrain::HeightField;
use foreplay_terrain::landform::{MapConfig, MapPlace};

use crate::house::Scene;

pub const WATER: f32 = -1.05;
const GROUND: u32 = 30;
const SIZE: f64 = 520.0;

fn hash(x: i64, y: i64) -> f64 {
    let mut h = (x as u32).wrapping_mul(0x8da6_b343) ^ (y as u32).wrapping_mul(0xd816_3841);
    h ^= h >> 13;
    h = h.wrapping_mul(0x5bd1_e995);
    h ^= h >> 15;
    f64::from(h & 0xff_ffff) / 16_777_215.0
}
fn noise(x: f64, y: f64) -> f64 {
    let (cx, cy) = (x.floor(), y.floor());
    let (fx, fy) = (x - cx, y - cy);
    let (fx, fy) = (fx * fx * (3.0 - 2.0 * fx), fy * fy * (3.0 - 2.0 * fy));
    let (i, j) = (cx as i64, cy as i64);
    let a = hash(i, j) + (hash(i + 1, j) - hash(i, j)) * fx;
    let b = hash(i, j + 1) + (hash(i + 1, j + 1) - hash(i, j + 1)) * fx;
    a + (b - a) * fy
}
fn fbm(x: f64, y: f64) -> f64 {
    0.55 * noise(x, y) + 0.30 * noise(x * 2.1 + 7.0, y * 2.1) + 0.15 * noise(x * 4.3, y * 4.3 + 3.0)
}
fn ease(a: f64, b: f64, x: f64) -> f64 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Signed distance to the shore, roughly in metres; positive over water.
pub fn lagoon(x: f64, z: f64) -> f64 {
    // a tongue of land round the rotunda, a bay on each side of it
    let ax = x.abs();
    let west = 35.5 - 21.0 * ease(24.0, 52.0, ax) + 26.0 * ease(66.0, 118.0, ax) + 1.6 * (noise(x * 0.09, 1.0) - 0.5);
    let east = 112.0 + 16.0 * (fbm(x * 0.021 + 4.0, 2.0) - 0.5) + 7.0 * (noise(x * 0.07, 9.0) - 0.5) - 34.0 * ease(60.0, 125.0, ax);
    let side = 122.0 + 10.0 * (noise(z * 0.05, 5.0) - 0.5) - ax;
    let mut d = (z - west).min(east - z).min(side);
    // the wooded island at the north end
    let i = 9.0 - ((x - 74.0) / 1.5).hypot(z - 58.0) + 3.0 * (noise(x * 0.2, z * 0.2) - 0.5);
    d = d.min(-i);
    d
}

/// Distance from the middle line of the path round the water, and whether it is there at all.
fn path_at(x: f64, z: f64) -> f64 {
    let d = lagoon(x, z);
    let shore = (d + 4.6).abs();
    // through the rotunda from east to west and round it
    let r = x.hypot(z);
    let round = (r - 29.5).abs() * if z < 31.0 { 1.0 } else { 9.0 };
    let through = if z.abs() < 31.0 { (x.abs() - 1.9).max(0.0) } else { 99.0 };
    shore.min(round).min(through + if r > 30.0 { 9.0 } else { 0.0 })
}

pub fn height(x: f64, z: f64) -> f64 {
    let d = lagoon(x, z);
    let floor = ease(33.0, 30.0, x.hypot(z));
    // banks rise from the edging stones; the lawn rolls a little
    let land = -0.42 + 0.42 * ease(0.5, 4.0, -d) + ease(9.0, 40.0, -d) * (1.7 * fbm(x * 0.02, z * 0.02) - 0.3) * ease(40.0, 70.0, x.hypot(z)) + 0.10 * (noise(x * 0.8, z * 0.8) - 0.5);
    let bed = -1.35 - 1.3 * ease(0.0, 9.0, d);
    let y = if d > 0.0 { bed } else { land };
    y * (1.0 - floor) - 0.012 * floor
}

/// Share of planting bed at a place.
fn bed_at(x: f64, z: f64) -> f64 {
    let d = -lagoon(x, z);
    let r = x.hypot(z);
    let shore = ease(0.0, 0.5, d) * ease(3.4, 2.6, d) * ease(0.35, 0.5, noise(x * 0.13, z * 0.13) + if z < 60.0 { 0.35 } else if x.abs() < 45.0 { -0.35 } else { -0.05 });
    let foot = ease(25.0, 25.6, r) * ease(28.4, 27.6, r) * ease(3.6, 4.6, x.abs()) * ease(3.6, 4.6, z.abs());
    let deep = if z < 40.0 && r > 31.0 { ease(0.42, 0.55, noise(x * 0.06 + 3.0, z * 0.06)) * ease(7.0, 9.0, d) } else { 0.0 };
    shore.max(foot).max(deep)
}

pub struct Land {
    pub field: HeightField,
}
impl Land {
    pub fn at(&self, x: f64, z: f64) -> f64 {
        f64::from(self.field.sample_bilinear(bevy_math::Vec2::new(x as f32, z as f32)))
    }
}

pub fn put(s: &mut Scene, proto: u32, at: DVec3, yaw: f64, k: DVec3, a: f32) {
    let t = DMat3::from_rotation_y(yaw);
    let c = [t.x_axis * k.x, t.y_axis * k.y, t.z_axis * k.z, at];
    let id = s.instances.len() as u32;
    s.instances.push(ScatterInstance { m: [0, 1, 2].map(|r| c.map(|v| v[r] as f32)), proto, seed: id.wrapping_mul(2_654_435_761) ^ 0x5bd1, a, sat: 0.0 });
}

/// Ground grown by TerrainForge over the drawn shape, in tiles.
pub fn ground(s: &mut Scene) -> Result<Land, Box<dyn std::error::Error>> {
    let cells = 1041u32;
    let (half, size) = (SIZE as f32 * 0.5, SIZE as f32);
    let cell = size / (cells - 1) as f32;
    let low = bevy_math::Vec2::new(-half, -half + 40.0);
    let mut g = HeightField::new(cells, cells, low, cell)?;
    let xz = |i: u32, j: u32| (f64::from(low.x + i as f32 * cell), f64::from(low.y + j as f32 * cell));
    for j in 0..cells {
        for i in 0..cells {
            let (x, z) = xz(i, j);
            g.data[(j * cells + i) as usize] = height(x, z) as f32;
        }
    }
    let mut config = MapConfig { seed: 1915, roads: 0, ..MapConfig::new(MapPlace::Highland) };
    (config.size_m, config.cells, config.origin) = (size, cells, low);
    config.paths.obstacles.push([0.0, 10.0, 130.0]);
    let map = config.grow_on(&g)?;
    // the city park keeps its own shape by the water; the grown relief comes in outside it
    let grown = map.height_field().clone();
    for (k, (own, new)) in g.data.iter_mut().zip(&grown.data).enumerate() {
        let (x, z) = xz(k as u32 % cells, k as u32 / cells);
        let far = ease(-55.0, -110.0, lagoon(x, z)) * ease(90.0, 150.0, x.hypot(z)) as f64;
        *own += ((*new - *own).clamp(-2.0, 2.0) as f64 * far) as f32;
    }
    let at = |i: u32, j: u32| g.data[(j.min(cells - 1) * cells + i.min(cells - 1)) as usize];
    let tile = 52u32;
    for j0 in (0..cells - 1).step_by(tile as usize) {
        for i0 in (0..cells - 1).step_by(tile as usize) {
            let mesh = |step: u32| {
                let n = tile / step;
                let mut l = ScatterLod::default();
                for b in 0..=n {
                    for a in 0..=n {
                        let (i, j) = (i0 + a * step, j0 + b * step);
                        let (x, z) = xz(i, j);
                        let nor = Vec3::new(at(i.saturating_sub(1), j) - at(i + 1, j), 2.0 * cell, at(i, j.saturating_sub(1)) - at(i, j + 1)).normalize();
                        let path = ease(1.9, 1.5, path_at(x, z)) as f32;
                        let bed = bed_at(x, z) as f32 * (1.0 - path);
                        let paved = if x.hypot(z) < 25.4 { 1.0 } else { 0.0 };
                        l.vertices.push(ScatterVertex { pos: [x as f32, at(i, j), z as f32], normal: nor.to_array(), uv: [path, bed], aux: paved });
                    }
                }
                for b in 0..n {
                    for a in 0..n {
                        let w = n + 1;
                        let q = [b * w + a, b * w + a + 1, (b + 1) * w + a + 1, (b + 1) * w + a];
                        l.indices.extend([q[0], q[2], q[1], q[0], q[3], q[2]]);
                    }
                }
                l
            };
            let mut fine = mesh(1);
            fine.min_px = 120.0;
            s.protos.push(ScatterPrototype { lods: vec![fine, mesh(4)], material: GROUND, two_sided: false });
            let p = s.protos.len() as u32 - 1;
            put(s, p, DVec3::ZERO, 0.0, DVec3::ONE, 0.0);
        }
    }
    Ok(Land { field: g })
}

/// The sheet of still water, for the clear layer.
pub fn water(clear: &mut Scene) {
    let mut l = ScatterLod::default();
    let n = 40u32;
    for b in 0..=n {
        for a in 0..=n {
            let (x, z) = (-150.0 + 300.0 * a as f32 / n as f32, 5.0 + 140.0 * b as f32 / n as f32);
            l.vertices.push(ScatterVertex { pos: [x, WATER, z], normal: [0.0, 1.0, 0.0], uv: [x, z], aux: 0.0 });
        }
    }
    for b in 0..n {
        for a in 0..n {
            let w = n + 1;
            let q = [b * w + a, b * w + a + 1, (b + 1) * w + a + 1, (b + 1) * w + a];
            l.indices.extend([q[0], q[2], q[1], q[0], q[3], q[2]]);
        }
    }
    clear.protos.push(ScatterPrototype { lods: vec![l], material: 21, two_sided: false });
    let p = clear.protos.len() as u32 - 1;
    put(clear, p, DVec3::ZERO, 0.0, DVec3::ONE, 0.0);
}

fn unoct(p: u32) -> Vec3 {
    let f = |v: u32| f32::from(v as u16 as i16) / 32767.0;
    let (x, y) = (f(p & 0xffff), f(p >> 16));
    let mut n = Vec3::new(x, 1.0 - x.abs() - y.abs(), y);
    if n.y < 0.0 {
        n = Vec3::new((1.0 - y.abs()) * x.signum(), n.y, (1.0 - x.abs()) * y.signum());
    }
    n.normalize_or(Vec3::Y)
}

fn oct(n: Vec3) -> u32 {
    let n = n / (n.x.abs() + n.y.abs() + n.z.abs());
    let (x, y) = if n.y >= 0.0 { (n.x, n.z) } else { ((1.0 - n.z.abs()) * n.x.signum(), (1.0 - n.x.abs()) * n.z.signum()) };
    let f = |v: f32| u32::from((v.clamp(-1.0, 1.0) * 32767.0).round() as i16 as u16);
    f(x) | f(y) << 16
}

/// Leaves of a grown tree: the first `share` of them, larger so that the crown keeps its area.
/// `needles` = 0 draws one folded blade for a leaf, else a spray of that many needles.
fn blades(leaves: &[Leaf], share: f32, height: f32, needles: usize) -> ScatterLod {
    let mut l = ScatterLod::default();
    let n = ((leaves.len() as f32 * share) as usize).max(1).min(leaves.len());
    let grow = (1.0 / share).sqrt().min(9.0);
    for (at, f) in leaves[..n].iter().enumerate() {
        let (nor, ax) = (unoct(f.normal), unoct(f.axis));
        let side = nor.cross(ax).normalize_or(Vec3::X);
        let base = Vec3::from(f.pos);
        let crown = Vec3::new(base.x, (base.y - height * 0.45) * 0.8, base.z).normalize_or(Vec3::Y);
        let up = if nor.dot(crown) < 0.0 { -nor } else { nor };
        let shade = (up * 0.6 + crown * 0.7 + Vec3::Y * 0.12).normalize();
        let ao = ((f.rank_ao >> 16) & 0xff) as f32 / 255.0;
        let mut blade = |foot: Vec3, ax: Vec3, side: Vec3, size: f32, half: f32| {
            let k = l.vertices.len() as u32;
            let mut push = |p: Vec3, u: f32, v: f32| l.vertices.push(ScatterVertex { pos: p.to_array(), normal: shade.to_array(), uv: [u, v], aux: ao });
            push(foot, 0.5, 0.0);
            push(foot + ax * size * 0.45 + side * half, 1.0, 0.45);
            push(foot + ax * size - up * size * 0.08, 0.5, 1.0);
            push(foot + ax * size * 0.45 - side * half, 0.0, 0.45);
            l.indices.extend([k, k + 1, k + 2, k, k + 2, k + 3]);
        };
        if needles == 0 {
            let size = f.size * grow;
            blade(base, ax, side, size, size * ((f.wind >> 16) & 0xff) as f32 / 254.0);
        } else {
            let size = f.size * grow.sqrt() * 1.35;
            for i in 0..needles {
                let q = [hash(at as i64, i as i64), hash(at as i64, i as i64 + 40), hash(at as i64, i as i64 + 80)].map(|v| v as f32 * 2.0 - 1.0);
                let t = i as f32 / needles as f32;
                let d = (ax * (0.55 + 0.4 * t) + side * q[0] * 0.95 + up * (q[1] * 0.45 + 0.1)).normalize();
                let s = d.cross(up + side * q[2]).normalize_or(side);
                blade(base + ax * size * 0.55 * t, d, s, size * (0.75 - 0.25 * t), size * 0.034 * grow * (9.0 / needles as f32));
            }
        }
    }
    l
}

/// Hangs long leafy withes from the crown of a tree, as a weeping willow has them.
fn weep(t: &mut TreeModel, strands: usize) {
    let own = t.leaves.clone();
    let mut out: Vec<(f64, Leaf)> = vec![];
    let step = (own.len() / strands).max(1);
    for (n, a) in own.iter().step_by(step).enumerate() {
        let k = n as i64;
        let p = Vec3::from(a.pos);
        if p.y < t.height * 0.42 {
            continue;
        }
        let away = Vec3::new(p.x, 0.0, p.z).normalize_or(Vec3::X);
        let reach = 0.35 + 0.8 * hash(k, 1) as f32;
        let low = 0.5 + (p.y - 0.5) * 0.75 * (hash(k, 2) as f32).powf(1.4);
        let long = p.y - low;
        let count = (long / 0.045) as usize;
        for i in 0..count {
            let s = i as f32 * 0.045;
            let sway = 0.10 * (s * 1.7 + hash(k, 3) as f32 * 6.0).sin();
            let out_ = reach * (1.0 - (-s * 1.6).exp());
            let q = p + away * out_ - Vec3::Y * (s - 0.25 * out_) + Vec3::new(-away.z, 0.0, away.x) * sway;
            let g = i as f32 * 2.4;
            let d = (Vec3::NEG_Y * 1.5 + Vec3::new(g.cos(), 0.0, g.sin())).normalize();
            let nor = d.cross(Vec3::new(-g.sin(), 0.2, g.cos())).normalize_or(Vec3::X);
            let shade = (0.45 + 0.5 * (Vec3::new(q.x, 0.0, q.z).length() / (t.height * 0.42)).min(1.0)) * 255.0;
            out.push((hash(k * 977 + i as i64, 7), Leaf { pos: q.to_array(), size: 0.13, normal: oct(nor), axis: oct(d), rank_ao: (shade as u32) << 16, wind: 24 << 16 }));
        }
    }
    // the prefix that a far tree draws must be spread over all strands
    out.sort_by(|a, b| a.0.total_cmp(&b.0));
    t.leaves = out.into_iter().map(|l| l.1).collect();
}

/// Adds bark and leaves of a tree; returns their prototypes.
pub fn tree(s: &mut Scene, t: &TreeModel, needles: usize) -> [u32; 2] {
    let vs: Vec<ScatterVertex> = t.bark.iter().map(|v| ScatterVertex { pos: v.pos, normal: unoct(v.normal).to_array(), uv: [0.0, v.pos[1]], aux: 0.0 }).collect();
    let part = |k: usize, px: f32| {
        // keep only the points this prefix uses
        let ix = &t.bark_index[..t.bark_counts[k] as usize];
        let top = ix.iter().copied().max().map_or(0, |m| m as usize + 1);
        ScatterLod { vertices: vs[..top].to_vec(), indices: ix.to_vec(), min_px: px }
    };
    let mut lods = vec![part(0, 900.0), part(1, 300.0), part(3, 0.0)];
    lods.retain(|l| l.indices.len() >= 3);
    if let Some(l) = lods.last_mut() {
        l.min_px = 0.0;
    }
    s.protos.push(ScatterPrototype { lods, material: 40, two_sided: false });
    let lod = |f: f32, px: f32| ScatterLod { min_px: px, ..blades(&t.leaves, f, t.height, if f == 1.0 { needles } else { needles.div_ceil(2) }) };
    s.protos.push(ScatterPrototype { lods: vec![lod(1.0, 900.0), lod(0.30, 330.0), lod(0.09, 110.0), lod(0.03, 0.0)], material: 41, two_sided: true });
    let n = s.protos.len() as u32;
    [n - 2, n - 1]
}

/// The weeping willow of the shore, as a Flora species: long hanging twigs, narrow leaves.
const WILLOW: Species = Species {
    name: "willow",
    crown: Crown::Umbrella,
    height: (8.0, 11.0),
    crown_base: 0.22,
    crown_radius: 0.42,
    points: 1500,
    step: 0.26,
    tropism: 0.02,
    droop: 0.42,
    twig: 0.004,
    leaf: LeafShape::Oval,
    leaf_len: 0.13,
    leaf_aspect: 0.17,
    leaf_density: 46.0,
    leader: 0.25,
    ..BIRCH
};

/// Trees, shrubs, edging stones, grass.
pub fn plant(s: &mut Scene, land: &Land, colonnade: &ColonnadeSpec, tubs: &[DVec3]) {
    let y = |x: f64, z: f64| land.at(x, z);
    let kinds: Vec<(&str, Species, u64, usize)> = vec![
        ("redwood", Species { height: (17.0, 24.0), girth: 1.1, leaf_density: REDWOOD.leaf_density * 2.2, ..REDWOOD }, 11, 2),
        ("pine", Species { height: (13.0, 17.0), crown_base: 0.10, crown_radius: 0.36, leaf_density: FIR.leaf_density * 1.8, ..FIR }, 5, 1),
        ("willow", WILLOW, 23, 2),
        ("plum", Species { height: (4.5, 6.0), crown_base: 0.25, crown_radius: 0.40, points: 900, leaf: LeafShape::Oval, leaf_len: 0.075, leaf_density: 40.0, ..OAK }, 31, 1),
        ("bush", Species { height: (1.6, 2.4), leaf_len: 0.055, leaf_density: 150.0, ..HAZEL }, 41, 2),
        ("fern", Species { height: (0.9, 1.2), ..FERN }, 51, 1),
        ("oak", Species { height: (13.0, 16.0), ..OAK }, 61, 1),
    ];
    let grown: Vec<Vec<TreeModel>> = std::thread::scope(|sc| {
        let h: Vec<_> = kinds.iter().map(|(_, sp, seed, n)| sc.spawn(move || (0..*n).map(|i| grow(sp, seed * 100 + i as u64)).collect::<Vec<_>>())).collect();
        h.into_iter().map(|h| h.join().expect("tree")).collect()
    });
    let mut grown = grown;
    grown[2].iter_mut().for_each(|t| weep(t, 1500));
    let mut id: Vec<Vec<[u32; 2]>> = Vec::new();
    for (i, (k, g)) in kinds.iter().zip(&grown).enumerate() {
        println!("{}: {}", k.0, g.iter().map(|t| format!("{:.1} m high, {} leaves", t.height, t.leaves.len())).collect::<Vec<_>>().join("; "));
        id.push(g.iter().map(|t| tree(s, t, if i < 2 { 14 } else { 0 })).collect());
    }
    let stand = |s: &mut Scene, kind: usize, x: f64, z: f64, k: f64, tone: f32, n: i64| {
        let set = &id[kind];
        let v = set[(hash(n, 17) * set.len() as f64) as usize % set.len()];
        let yaw = hash(n, 3) * 6.283;
        for (p, a) in [(v[0], 0.0), (v[1], tone)] {
            put(s, p, DVec3::new(x, y(x, z) - 0.06, z), yaw, DVec3::new(k, k * (0.92 + 0.16 * hash(n, 5)), k), a);
        }
    };
    // by hand after "March 2018 (1460)": willows and a pine at the foot of the rotunda, redwoods at
    // its sides; more redwoods in front of the hall
    let big: &[(usize, f64, f64, f64, f32)] = &[
        (2, -26.5, 30.0, 0.95, 2.0),
        (2, -5.6, 32.6, 0.80, 2.0),
        (2, 13.5, 32.2, 0.92, 2.0),
        (1, 20.0, 27.5, 1.0, 1.0),
        (0, 33.0, 19.0, 0.85, 1.0),
        (0, 37.0, 14.0, 0.72, 1.0),
        (0, -38.0, 16.0, 0.72, 1.0),
        (0, -44.0, 3.0, 0.9, 1.0),
        (3, -33.0, 8.0, 1.0, 3.0),
        (3, 31.0, 6.0, 1.1, 3.0),
        (6, 74.0, 57.0, 0.8, 0.0),
        (2, 67.0, 60.0, 0.8, 2.0),
        (4, 79.0, 55.0, 1.3, 4.0),
        (4, 70.0, 53.0, 1.2, 4.0),
    ];
    for (n, &(k, x, z, size, tone)) in big.iter().enumerate() {
        stand(s, k, x, z, size, tone, n as i64);
    }
    // a belt of redwoods between colonnade and hall
    for n in 0..44i64 {
        let a = (hash(n, 71) - 0.5) * 1.05;
        let r = colonnade.radius + 9.0 + 5.0 * hash(n, 72);
        let (x, z) = (r * a.sin(), colonnade.centre - r * a.cos());
        if x.hypot(z) < 34.0 || x.abs() < 6.0 {
            continue;
        }
        stand(s, if n % 5 == 0 { 3 } else { 0 }, x, z, 0.55 + 0.4 * hash(n, 73), if n % 5 == 0 { 3.0 } else { 1.0 }, n + 100);
    }
    // trees on the eastern lawn, away from the views over the water
    for n in 0..26i64 {
        let (x, z) = (-160.0 + 320.0 * hash(n, 81), 128.0 + 60.0 * hash(n, 82));
        if x.abs() < 62.0 && z < 175.0 || lagoon(x, z) > -11.0 {
            continue;
        }
        stand(s, [6, 1, 0][(n % 3) as usize], x, z, 0.8 + 0.3 * hash(n, 83), if n % 3 == 0 { 0.0 } else { 1.0 }, n + 200);
    }
    // shrubs fill the beds
    let mut n = 1000i64;
    for i in -130..130i64 {
        for j in -45..130i64 {
            n += 1;
            let (x, z) = (i as f64 + hash(n, 1), j as f64 + hash(n, 2));
            if bed_at(x, z) < 0.55 || path_at(x, z) < 2.2 || hash(n, 6) > 0.52 {
                continue;
            }
            let r = x.hypot(z);
            if r < 25.8 || colonnade.near(x, z) < 2.4 {
                continue;
            }
            let low = lagoon(x, z) > -3.4;
            let (kind, size) = if hash(n, 7) < 0.28 { (5, 0.9) } else { (4, if low { 0.36 } else { 0.62 }) };
            stand(s, kind, x, z, size * (0.7 + 0.6 * hash(n, 8)), if hash(n, 9) < 0.12 { 3.0 } else { 4.0 }, n);
        }
    }
    for (n, t) in tubs.iter().enumerate() {
        for (p, a) in [(id[4][n % 2][0], 0.0), (id[4][n % 2][1], 4.0)] {
            put(s, p, *t, n as f64 * 1.7, DVec3::splat(0.42), a);
        }
    }
    edging(s, land);
    turf(s, land);
}

/// Rubble stones set along the water.
fn edging(s: &mut Scene, land: &Land) {
    let kinds: Vec<u32> = (0..6)
        .map(|k| {
            let n = 20usize;
            let mut l = ScatterLod::default();
            for j in 0..=n {
                for i in 0..=2 * n {
                    let (a, b) = (std::f64::consts::PI * i as f64 / n as f64, std::f64::consts::PI * j as f64 / n as f64);
                    let d = DVec3::new(b.sin() * a.cos(), b.cos(), b.sin() * a.sin());
                    let mut r = 1.2f64;
                    let mut flat = d;
                    for q in 0..13 {
                        let (u, v) = (hash(k * 31 + q, 5) * 6.283, hash(k * 17 + q, 9) * 2.0 - 1.0);
                        let c = (1.0 - v * v).sqrt();
                        let t = d.dot(DVec3::new(c * u.cos(), v, c * u.sin()));
                        if t > 0.05 {
                            let cut = (0.62 + 0.4 * hash(k * 7 + q, 77)) / t;
                            if cut < r {
                                r = cut;
                                flat = DVec3::new(c * u.cos(), v, c * u.sin());
                            }
                        }
                    }
                    let p = d * r * DVec3::new(1.0, 0.62, 0.8);
                    l.vertices.push(ScatterVertex { pos: p.as_vec3().to_array(), normal: ((flat * 0.8 + d * 0.2) / DVec3::new(1.0, 0.62, 0.8)).normalize().as_vec3().to_array(), uv: [0.0; 2], aux: 0.0 });
                }
            }
            let w = 2 * n + 1;
            for j in 0..n {
                for i in 0..2 * n {
                    let q = [j * w + i, j * w + i + 1, (j + 1) * w + i + 1, (j + 1) * w + i].map(|k| k as u32);
                    l.indices.extend([q[0], q[1], q[2], q[0], q[2], q[3]]);
                }
            }
            s.protos.push(ScatterPrototype { lods: vec![l], material: 3, two_sided: false });
            s.protos.len() as u32 - 1
        })
        .collect();
    let mut n = 0i64;
    let step = 0.55;
    let cells = (300.0 / step) as i64;
    for i in 0..cells {
        for j in 0..(150.0 / step) as i64 {
            n += 1;
            let (x, z) = (-150.0 + step * (i as f64 + hash(n, 1)), 0.0 + step * (j as f64 + hash(n, 2)));
            let d = lagoon(x, z);
            if !(-0.55..0.45).contains(&d) {
                continue;
            }
            for up in 0..2 {
                let k = 0.24 + 0.26 * hash(n, 3 + up);
                let at = DVec3::new(x, land.at(x, z).max(-1.25) + 0.05 + 0.32 * up as f64 * hash(n, 9), z);
                put(s, kinds[(hash(n, 4 + up) * 5.99) as usize], at, hash(n, 5 + up) * 6.28, DVec3::splat(k), 0.0);
            }
        }
    }
}

/// Tufts of grass near where people stand.
fn turf(s: &mut Scene, land: &Land) {
    let tuft = |seed: i64, blades: usize| {
        let mut l = ScatterLod::default();
        for b in 0..blades as i64 {
            let q = [hash(seed, b * 5), hash(seed, b * 5 + 1), hash(seed, b * 5 + 2), hash(seed, b * 5 + 3)].map(|v| v as f32);
            let a = q[0] * 6.283;
            let foot = Vec3::new(a.cos(), 0.0, a.sin()) * 0.17 * q[1].sqrt();
            let h = 0.05 + 0.07 * q[2];
            let lean = Vec3::new((a + q[3]).cos(), 0.0, (a + q[3]).sin()) * h * 0.6;
            let side = Vec3::new(-a.sin(), 0.0, a.cos()) * 0.0028 * (0.05f32 / 0.05).max(1.0) * if blades < 12 { 3.0 } else { 1.0 };
            let k = l.vertices.len() as u32;
            for (p, v) in [(foot - side, 0.0), (foot + side, 0.0), (foot + lean * 0.4 + Vec3::Y * h * 0.62 + side * 0.7, 0.6), (foot + lean + Vec3::Y * h, 1.0)] {
                l.vertices.push(ScatterVertex { pos: p.to_array(), normal: Vec3::new(a.cos() * 0.4, 1.0, a.sin() * 0.4).normalize().to_array(), uv: [0.5, v], aux: 0.0 });
            }
            l.indices.extend([k, k + 1, k + 2, k, k + 2, k + 3]);
        }
        l
    };
    let kinds: Vec<u32> = (0..4)
        .map(|k| {
            s.protos.push(ScatterPrototype { lods: vec![ScatterLod { min_px: 26.0, ..tuft(k, 46) }, tuft(k, 9)], material: 42, two_sided: true });
            s.protos.len() as u32 - 1
        })
        .collect();
    let mut n = 0i64;
    for i in 0..640i64 {
        for j in 0..200i64 {
            n += 1;
            let (x, z) = (-64.0 + 0.2 * (i as f64 + hash(n, 1)), 112.0 + 0.2 * (j as f64 + hash(n, 2)));
            let p = DVec2::new(x, z);
            if lagoon(x, z) > -0.8 || path_at(x, z) < 1.75 || bed_at(x, z) > 0.4 || !p.is_finite() {
                continue;
            }
            put(s, kinds[(hash(n, 3) * 3.99) as usize], DVec3::new(x, land.at(x, z) - 0.005, z), hash(n, 4) * 6.28, DVec3::splat(0.8 + 0.5 * hash(n, 5)), 0.0);
        }
    }
}
