// SPDX-License-Identifier: GPL-3.0-only
//! The island's trees, bushes, ferns and dune grass, grown by Flora with real leaves.
//!
//! `data/trees.json` names a plant of Flora, a seed and its sliders for every name that
//! `vegetation.rs` plants, so another plant or a newer grower takes over by changing one line
//! there. Each is grown in steps of detail: [`InstancedSet::far`](crate::mesh::InstancedSet).

use crate::mesh::{Mesh, Vertex, mat};
use bevy_math::{Quat, Vec2, Vec3};
use foreplay_flora::garden::{Dial, LandLod, LandMesh, LandPlant, Sort, Style, Tissue};
use rayon::prelude::*;
use serde::Deserialize;
use std::collections::BTreeMap;

/// `Vertex::aux` of bark on the trunk, on limbs that one walks under or through, and of smooth
/// stems such as a palm's.
pub const TRUNK: f32 = 5.0;
pub const LIMB: f32 = 6.0;
pub const SMOOTH: f32 = 7.0;

/// From how many metres on, how fine, and room for how many vertices of leaves.
const STEPS: [(f32, LandLod, usize); 5] = [
    (0.0, LandLod::Near, 170_000),
    (12.0, LandLod::Middle, 42_000),
    (38.0, LandLod::Far, 12_000),
    (110.0, LandLod::Distant, 3_000),
    (280.0, LandLod::Distant, 900),
];
/// A palm has a count of leaflets of its own for each step.
const PALM_STEPS: [(f32, LandLod, usize); 4] = [(0.0, LandLod::Near, 0), (18.0, LandLod::Middle, 0), (55.0, LandLod::Far, 0), (190.0, LandLod::Distant, 0)];

/// A bush is walked past, not under.
const BUSH_STEPS: [(f32, LandLod, usize); 5] = [
    (0.0, LandLod::Near, 60_000),
    (7.0, LandLod::Middle, 20_000),
    (22.0, LandLod::Far, 6_500),
    (60.0, LandLod::Distant, 2_000),
    (150.0, LandLod::Distant, 640),
];
/// Bananas, ferns and grass have their own count of leaves for each step.
const BANANA_STEPS: [(f32, LandLod, usize); 4] = [(0.0, LandLod::Near, 0), (12.0, LandLod::Middle, 0), (35.0, LandLod::Far, 0), (90.0, LandLod::Distant, 0)];
const LOW_STEPS: [(f32, LandLod, usize); 3] = [(0.0, LandLod::Near, 0), (4.0, LandLod::Middle, 0), (14.0, LandLod::Far, 0)];
/// From here on a fern has a few wide fronds.
const FERN_THIN_M: f32 = 45.0;

#[derive(Debug, Deserialize)]
struct Role {
    plant: String,
    seed: u64,
    #[serde(default)]
    dials: BTreeMap<String, f32>,
    /// Its leaves are silvery beneath.
    #[serde(default)]
    silver: bool,
}

/// Meshes of one tree, each from so many metres on.
pub type Steps = Vec<(f32, Mesh)>;

/// Every tree by its name in `data/trees.json`, finest first, each from so many metres on.
///
/// # Panics
/// When the data file names a plant or a slider that Flora does not have.
#[must_use]
pub fn grow_all() -> BTreeMap<String, Steps> {
    grow_where(|_| true)
}

/// Filter roles before growing any meshes. Each role carries its own seed.
pub(crate) fn grow_where(keep: impl Fn(&str) -> bool) -> BTreeMap<String, Steps> {
    let t = std::time::Instant::now();
    let mut chosen = roles();
    chosen.retain(|name, _| keep(name));
    let out = chosen.into_par_iter().map(|(name, r)| {
        let steps = grow(&name, &r);
        (name, steps)
    }).collect();
    crate::load_log::note(&format!("[trees] grown in {:?}", t.elapsed()));
    out
}

/// One of them.
///
/// # Panics
/// When there is no such name in `data/trees.json`.
#[must_use]
pub fn grow_one(name: &str) -> Steps {
    grow(name, roles().get(name).unwrap_or_else(|| panic!("no tree {name} in data/trees.json")))
}

/// The finest mesh, and the others for [`InstancedSet::far`](crate::mesh::InstancedSet).
#[must_use]
pub fn split(mut steps: Steps) -> (Mesh, Steps) {
    let near = if steps.is_empty() { Mesh::default() } else { steps.remove(0).1 };
    (near, steps)
}

fn roles() -> BTreeMap<String, Role> {
    serde_json::from_str(include_str!("../data/trees.json")).expect("data/trees.json")
}

fn grow(name: &str, r: &Role) -> Steps {
    let plant = LandPlant::from_slug(&r.plant).unwrap_or_else(|| panic!("{name}: no plant {}", r.plant));
    let mut style = Style::new(plant);
    for (key, to) in &r.dials {
        let dial = Dial::ALL.into_iter().find(|d| d.key() == key).unwrap_or_else(|| panic!("{name}: no slider {key}"));
        assert_eq!(style.set(dial, *to), Some(*to), "{name}: {key}");
    }
    let palm = plant == LandPlant::CoconutPalm;
    let bush = plant.sort() == Sort::Shrub;
    let list: &[_] = match plant.sort() {
        _ if palm => &PALM_STEPS,
        _ if plant == LandPlant::Banana => &BANANA_STEPS,
        Sort::Tree => &STEPS,
        Sort::Shrub => &BUSH_STEPS,
        _ => &LOW_STEPS,
    };
    let mut raw: Vec<LandMesh> = list.iter().map(|&(_, lod, room)| style.grow_within(r.seed, lod, room)).collect();
    let mut from: Vec<f32> = list.iter().map(|s| s.0).collect();
    if plant.sort() == Sort::Fern {
        let mut few = style;
        few.set(Dial::Fullness, 0.38 * style.get(Dial::Fullness).unwrap_or(1.0));
        few.set(Dial::LeafSize, 1.5);
        let mut thin = few.grow(r.seed, LandLod::Distant);
        // wider fronds, but no taller fern
        let squash = raw[0].bounds()[1].y / thin.bounds()[1].y.max(1e-3);
        for v in &mut thin.vertices {
            v.position[1] *= squash;
        }
        raw.push(thin);
        from.push(FERN_THIN_M);
    }
    // all steps sway and turn alike, by the size of the finest
    let [lo, hi] = raw[0].bounds();
    let (high, wide) = (hi.y, (hi - lo).with_y(0.0).max_element() * 0.5);
    let trunk = trunk_radius(&raw[0]);
    // the level turns a palm by where its crown leans
    let turn = if palm {
        let top = middle(&raw[0], high * 0.45, high * 0.55);
        Quat::from_rotation_y(-top.x.atan2(top.y))
    } else {
        Quat::IDENTITY
    };
    let bake = |m: &LandMesh| {
        // how light a leaf is says how deep inside the crown it hangs
        let light = |v: &foreplay_flora::garden::LandVertex| v.color[1];
        let mut all: Vec<f32> = m.vertices.iter().filter(|v| v.tissue == Tissue::Leaf).map(light).collect();
        all.sort_by(f32::total_cmp);
        let bright = all.get(all.len() * 9 / 10).copied().unwrap_or(1.0).max(1e-3);
        let vertices = m.vertices.iter().map(|v| {
            let p = Vec3::from(v.position);
            let reach = Vec2::new(p.x, p.z).length();
            let (id, aux) = match v.tissue {
                Tissue::Wood if palm => (mat::BARK, SMOOTH),
                // the heart of a bush is as far as one gets into it
                Tissue::Wood if bush => (mat::BARK, if reach > 0.45 { LIMB } else { TRUNK }),
                Tissue::Wood if p.y < 2.5 && reach > trunk * 1.6 + 0.04 => (mat::BARK, LIMB),
                Tissue::Wood => (mat::BARK, TRUNK),
                _ => (mat::LEAF, v.glow + if r.silver { 2.0 } else { 0.0 }),
            };
            let up = (p.y / high).clamp(0.0, 1.0);
            Vertex {
                pos: (turn * p).to_array(),
                normal: (turn * Vec3::from(v.normal)).to_array(),
                uv: v.leaf,
                color: [v.color[0], v.color[1], v.color[2], 1.0],
                mat: id,
                aux,
                wind: (up * up.sqrt() * (0.25 + 0.75 * (reach / wide).min(1.0))).clamp(0.0, 1.0),
                ao: if v.tissue == Tissue::Leaf { (light(v) / bright).clamp(0.3, 1.0) } else { 0.92 },
            }
        });
        Mesh { vertices: vertices.collect(), indices: m.indices.clone() }
    };
    from.into_iter().zip(&raw).map(|(d, m)| (d, bake(m))).collect()
}

/// Middle of the wood between two heights.
fn middle(m: &LandMesh, from: f32, to: f32) -> Vec2 {
    let (mut sum, mut n) = (Vec2::ZERO, 0.0);
    for v in m.vertices.iter().filter(|v| v.tissue == Tissue::Wood && (from..to).contains(&v.position[1])) {
        sum += Vec2::new(v.position[0], v.position[2]);
        n += 1.0;
    }
    sum / f32::max(n, 1.0)
}

/// The trunk just over the ground. A tree's wood is listed from the foot of its trunk upwards,
/// so its first corners are the lowest ring, whatever hangs down beside it.
fn trunk_radius(m: &LandMesh) -> f32 {
    let wood = m.vertices.iter().filter(|v| v.tissue == Tissue::Wood).take(8);
    wood.map(|v| Vec2::new(v.position[0], v.position[2]).length()).fold(0.0, f32::max)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_tree_grows_lighter_with_distance() {
        for (name, steps) in &grow_all() {
            let tris: Vec<usize> = steps.iter().map(|s| s.1.triangle_count()).collect();
            let high = steps[0].1.bounds().1.y;
            eprintln!("{name:14} {high:5.1} m, {tris:?} triangles");
            assert!(tris.windows(2).all(|w| w[1] * 4 < w[0] * 3), "{name}: {tris:?}");
            assert!(tris[tris.len() - 1] < 1_800, "{name}: {tris:?}");
            for (_, m) in steps {
                let top = m.bounds().1.y;
                // the thinnest tips of grass are not drawn far off, and a bush has larger flowers there
                let off = if name.contains("grass") { 0.25 } else if name.contains("shrub") { 0.16 } else { 0.12 };
                assert!((top / high - 1.0).abs() < off, "{name}: {top} m of {high} m");
            }
        }
    }

    #[test]
    fn a_trunk_is_as_wide_as_one_walks_into() {
        for (name, steps) in &grow_all() {
            let near = steps[0].1.vertices.iter().filter(|v| v.mat == mat::BARK && v.aux != LIMB && v.pos[1] < 1.5);
            if near.clone().next().is_none() {
                // ferns, grass and soft stems give way
                assert!(["fern", "beach_grass", "big_leaf", "town_"].iter().any(|n| name.starts_with(n)), "{name} has no trunk");
                continue;
            }
            let r = near.map(|v| Vec2::new(v.pos[0], v.pos[2]).length()).fold(0.0, f32::max);
            eprintln!("{name:14} trunk {r:.2} m");
            assert!((0.1..1.1).contains(&r), "{name}: {r} m");
        }
    }
}
