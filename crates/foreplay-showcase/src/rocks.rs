// SPDX-License-Identifier: GPL-3.0-only
//! The island's loose rocks, cut by RockForge (`foreplay-quarry`).
//!
//! `data/rocks.json` names a stone of the quarry, a seed and its sliders for every name that
//! `vegetation.rs` strews, so another stone or a newer cutter takes over by changing one line
//! there. Each comes in steps of detail: [`InstancedSet::far`](crate::mesh::InstancedSet).

use crate::cave::file;
use crate::mesh::{Mesh, Vertex, mat};
use crate::trees::Steps;
use bevy_math::{Vec2, Vec3};
use foreplay_bouquet::{Ask, Settings, Shelf, Value};
use foreplay_quarry::columns::Column;
use foreplay_quarry::{Lithology, StoneSpec, quarry};
use rayon::prelude::*;
use serde::Deserialize;
use std::collections::BTreeMap;

const ROLES: &str = include_str!("../data/rocks.json");

/// From how many metres on each of the quarry's levels is drawn.
const FROM: [f32; 5] = [0.0, 5.0, 16.0, 45.0, 130.0];
/// Small stones begin with the second level, and get fewer sooner.
const FROM_SMALL: [f32; 3] = [0.0, 8.0, 28.0];
/// Basalt columns: worn blocks, plain blocks, prisms.
const FROM_COLUMNS: [f32; 3] = [0.0, 32.0, 120.0];

/// The ground lies this far under the origin of a rock of size 1: `vegetation.rs` lifts each by
/// as much.
const GROUND: f32 = -0.3;

#[derive(Debug, Deserialize)]
struct Role {
    stone: String,
    seed: u64,
    #[serde(default)]
    dials: BTreeMap<String, f32>,
    /// Half its width, its top over the origin and half its depth: what the level counts on.
    /// Without it the rock stays as it was cut, its origin at the ground.
    fit: Option<[f32; 3]>,
}

impl Role {
    fn settings(&self) -> Settings {
        Settings(self.dials.iter().map(|(k, v)| (k.clone(), Value::Number(*v))).collect())
    }
}

fn roles() -> BTreeMap<String, Role> {
    serde_json::from_str(ROLES).expect("data/rocks.json")
}

/// Every rock by its name in `data/rocks.json`, finest first, each from so many metres on. Cutting
/// them takes seconds, so they are kept in a file whose name changes with the code and the data.
#[must_use]
pub fn all() -> BTreeMap<String, Steps> {
    const NAME: &str = "island-rocks-";
    let names: Vec<String> = roles().into_keys().collect();
    let mut key = file::hash(foreplay_quarry::cook_id(), include_bytes!("rocks.rs"));
    key = file::hash(key, ROLES.as_bytes());
    let path = file::folder().map(|d| d.join(format!("{NAME}{key:016x}.bin")));
    let kept = path.as_deref().and_then(file::read).and_then(|b| unpack(&b, vertex));
    if let Some(all) = kept.and_then(|m| deal(&names, m)) {
        return basalt(all);
    }
    let t = std::time::Instant::now();
    let out: BTreeMap<String, Steps> = roles().into_par_iter().map(|(name, r)| { let s = cut(&name, &r); (name, s) }).collect();
    crate::load_log::note(&format!("[rocks] {} cut in {:?}", out.len(), t.elapsed()));
    let meshes: Vec<&Mesh> = out.values().flatten().map(|s| &s.1).collect();
    if let Some(Err(e)) = path.map(|p| file::write(&p, NAME, &pack(&meshes))) {
        crate::load_log::note(&format!("[rocks] not kept: {e}"));
    }
    basalt(out)
}

/// The columns get their own look. The file does not say which rock is which.
fn basalt(mut all: BTreeMap<String, Steps>) -> BTreeMap<String, Steps> {
    for v in all.iter_mut().filter(|r| r.0.contains("column")).flat_map(|r| r.1).flat_map(|s| &mut s.1.vertices) {
        v.mat = mat::BASALT;
    }
    all
}

/// The columns of the sea stack of that number: its origin is in the middle, at sea level.
#[must_use]
pub fn stack_columns(k: usize) -> Vec<Column> {
    let name = format!("columns_stack_{k}");
    let r = roles().remove(&name).unwrap_or_else(|| panic!("no {name} in data/rocks.json"));
    foreplay_quarry::kinds::columns(&r.stone, &r.settings(), r.seed).unwrap_or_else(|| panic!("{name}: {} has no columns", r.stone))
}

/// How high the column under a place stands, if there is one.
#[must_use]
pub fn stands(columns: &[Column], p: Vec2) -> Option<f32> {
    let near = columns.iter().min_by(|a, b| a.stand.distance_squared(p).total_cmp(&b.stand.distance_squared(p)))?;
    (near.stand.distance(p) < 1.0).then_some(near.top)
}

/// The meshes of a file under their names again. How many a rock has follows from its name.
fn deal(names: &[String], meshes: Vec<Mesh>) -> Option<BTreeMap<String, Steps>> {
    let mut meshes = meshes.into_iter();
    let all = names.iter().map(|n| Some((n.clone(), steps(n).iter().map(|d| Some((*d, meshes.next()?))).collect::<Option<Steps>>()?))).collect::<Option<_>>()?;
    meshes.next().is_none().then_some(all)
}

fn steps(name: &str) -> &'static [f32] {
    match name {
        n if n.contains("pebble") => &FROM_SMALL,
        n if n.contains("column") => &FROM_COLUMNS,
        _ => &FROM,
    }
}

fn cut(name: &str, r: &Role) -> Steps {
    let mut shelf = Shelf::default();
    foreplay_quarry::kinds::stock(&mut shelf);
    let kind = shelf.get(&r.stone).unwrap_or_else(|| panic!("{name}: no stone {}", r.stone));
    for key in r.dials.keys() {
        assert!(kind.settings().iter().any(|s| s.key == *key), "{name}: no slider {key}");
    }
    let grown = kind.grow(&Ask::new(&r.settings(), r.seed)).unwrap_or_else(|e| panic!("{name}: {e}"));
    let lods = &grown.parts[0].lods;
    // the level seats and collides by its size, so it is stretched the last few percent
    let (mut lo, mut hi) = (Vec3::MAX, Vec3::MIN);
    for v in &lods[0].vertices {
        lo = lo.min(v.pos.into());
        hi = hi.max(v.pos.into());
    }
    let (mid, by, ground) = match r.fit {
        Some(fit) => (((lo + hi) * 0.5).with_y(0.0), Vec3::new(2.0 * fit[0] / (hi.x - lo.x), (fit[1] - GROUND) / hi.y, 2.0 * fit[2] / (hi.z - lo.z)), GROUND),
        None => (Vec3::ZERO, Vec3::ONE, 0.0),
    };
    let skip = usize::from(name.contains("pebble"));
    let last = lods.len() - 1;
    let step = |(k, from): (usize, &f32)| {
        let l = &lods[(k + skip).min(last)];
        let vertices = l.vertices.iter().map(|v| {
            let p = (Vec3::from(v.pos) - mid) * by + Vec3::Y * ground;
            vertex(p, (Vec3::from(v.normal) / by).normalize_or(Vec3::Y), v.uv, v.aux)
        });
        (*from, Mesh { vertices: vertices.collect(), indices: l.indices.clone() })
    };
    steps(name).iter().enumerate().map(step).collect()
}

/// A block of limestone about 1 m in half-size, finest first, each from so many metres on.
pub(crate) fn limestone(k: usize) -> Steps {
    const HALF: [Vec3; 4] = [Vec3::new(1.0, 0.85, 1.0), Vec3::new(1.35, 0.55, 1.0), Vec3::new(0.9, 1.15, 0.95), Vec3::new(1.5, 0.7, 0.8)];
    let mut s = StoneSpec::new(Lithology::Limestone, HALF[k % HALF.len()] * 2.0, 101 + k as u64);
    s.buried = 0.2;
    s.cells = if cfg!(debug_assertions) { 24 } else { 40 };
    let rock = quarry(&s).expect("a limestone block");
    let mesh = |k: usize| {
        let l = &rock.lods[k];
        Mesh { vertices: l.vertices.iter().map(|v| vertex(v.pos.into(), v.normal.into(), v.uv, v.aux)).collect(), indices: l.indices.clone() }
    };
    FROM.iter().take(rock.lods.len()).enumerate().map(|(k, from)| (*from, mesh(k))).collect()
}

/// A corner of [`mat::STONE`].
pub(crate) fn vertex(p: Vec3, n: Vec3, uv: [f32; 2], open: f32) -> Vertex {
    Vertex { pos: p.to_array(), normal: n.to_array(), uv, color: [1.0; 4], mat: mat::STONE, aux: open, wind: 0.0, ao: open }
}

/// Every mesh for a file: its number of vertices and indices, then the vertices as nine numbers
/// (place, normal, uv, aux), then the indices.
pub(crate) fn pack(meshes: &[&Mesh]) -> Vec<u8> {
    let mut out = Vec::new();
    for m in meshes {
        out.extend_from_slice(bytemuck::cast_slice(&[m.vertices.len() as u32, m.indices.len() as u32]));
        for v in &m.vertices {
            let [x, y, z] = v.pos;
            let [a, b, c] = v.normal;
            out.extend_from_slice(bytemuck::cast_slice(&[x, y, z, a, b, c, v.uv[0], v.uv[1], v.aux]));
        }
        out.extend_from_slice(bytemuck::cast_slice(&m.indices));
    }
    out
}

/// The meshes of [`pack`]; `None` if the file is damaged.
pub(crate) fn unpack(b: &[u8], vertex: impl Fn(Vec3, Vec3, [f32; 2], f32) -> Vertex) -> Option<Vec<Mesh>> {
    let mut words = b.chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).peekable();
    let mut out = Vec::new();
    while words.peek().is_some() {
        let (nv, ni) = (words.next()? as usize, words.next()? as usize);
        if (nv * 9 + ni) * 4 > b.len() {
            return None;
        }
        let mut m = Mesh::new();
        for _ in 0..nv {
            let mut f = [0.0f32; 9];
            for f in &mut f {
                *f = f32::from_bits(words.next()?);
            }
            m.vertices.push(vertex(Vec3::new(f[0], f[1], f[2]), Vec3::new(f[3], f[4], f[5]), [f[6], f[7]], f[8]));
        }
        m.indices = words.by_ref().take(ni).collect();
        if m.indices.len() != ni || m.indices.iter().any(|i| *i as usize >= nv) {
            return None;
        }
        out.push(m);
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rocks_fit_their_places_and_come_back_from_their_file() {
        let rocks = all();
        for (name, r) in &roles() {
            let steps = &rocks[name];
            let tris: Vec<usize> = steps.iter().map(|s| s.1.triangle_count()).collect();
            let [lo, hi] = [steps[0].1.bounds().0, steps[0].1.bounds().1];
            eprintln!("{name:18} {tris:?} {lo:.2} {hi:.2}");
            assert!(tris.windows(2).all(|w| w[1] * 2 < w[0] || w[0] < 1_000), "{name}: {tris:?}");
            let Some(fit) = r.fit else { continue };
            for (_, m) in steps {
                let (lo, hi) = m.bounds();
                assert!((hi.x - fit[0]).abs() < 0.12 && (hi.y - fit[1]).abs() < 0.12 && (hi.z - fit[2]).abs() < 0.12, "{name}: {hi}");
                // it goes on under the ground, for a slope to show no gap
                assert!(lo.y < GROUND - 0.15, "{name}: its foot is at {}", lo.y);
            }
        }
        let meshes: Vec<&Mesh> = rocks.values().flatten().map(|s| &s.1).collect();
        let names: Vec<String> = rocks.keys().cloned().collect();
        let bytes = pack(&meshes);
        let back = unpack(&bytes, vertex).and_then(|m| deal(&names, m)).expect("the same rocks");
        assert_eq!(pack(&back.values().flatten().map(|s| &s.1).collect::<Vec<_>>()), bytes);
        assert!(unpack(&bytes[..bytes.len() - 8], vertex).is_none());
    }
}
