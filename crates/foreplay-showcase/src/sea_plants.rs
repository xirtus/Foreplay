// SPDX-License-Identifier: GPL-3.0-only
//! The kelp and sea grass round the island, grown by Flora under water (`foreplay-seaflora`).
//!
//! `data/sea_plants.json` names a plant and a seed for every name that `vegetation.rs` plants, so
//! another plant or a newer grower takes over by changing one line there. Kelp is grown for the
//! depth it stands in, as its canopy lies under the surface.

use crate::mesh::{Mesh, Vertex, mat};
use crate::trees::Steps;
use foreplay_seaflora::kelp::{self, KelpSpec};
use foreplay_seaflora::{SeaLod, SeaMesh, SeaPlant, Skin, grow};
use rayon::prelude::*;
use serde::Deserialize;
use std::collections::BTreeMap;

/// From how many metres on, and how fine. Water hides what is further off.
const SMALL: [(f32, SeaLod); 3] = [(0.0, SeaLod::Near), (4.0, SeaLod::Middle), (12.0, SeaLod::Far)];
const KELP: [(f32, SeaLod); 3] = [(0.0, SeaLod::Near), (9.0, SeaLod::Middle), (26.0, SeaLod::Far)];
/// Nobody sees them from further off, in the water or through it.
const UNSEEN: [f32; 2] = [60.0, 130.0];
/// The top of the canopy stays this far under the still sea, for the waves not to bare it.
const UNDER: f32 = 0.35;

#[derive(Debug, Deserialize)]
struct Role {
    plant: String,
    seed: u64,
    /// For kelp: metres of water it is grown for.
    deep: Option<f32>,
    fronds: Option<u32>,
}

fn roles() -> BTreeMap<String, Role> {
    serde_json::from_str(include_str!("../data/sea_plants.json")).expect("data/sea_plants.json")
}

/// Every sea plant by its name, finest first, each from so many metres on.
///
/// # Panics
/// When the data file names a plant that does not exist.
#[must_use]
pub fn all() -> BTreeMap<String, Steps> {
    roles().into_par_iter().map(|(name, r)| { let s = grown(&name, &r); (name, s) }).collect()
}

fn grown(name: &str, r: &Role) -> Steps {
    let plant = SeaPlant::ALL.into_iter().find(|p| p.slug() == r.plant).unwrap_or_else(|| panic!("{name}: no sea plant {}", r.plant));
    let list = if r.deep.is_some() { &KELP } else { &SMALL };
    let raw: Vec<SeaMesh> = list
        .iter()
        .map(|&(_, lod)| match r.deep {
            Some(depth_m) => kelp::grow(&KelpSpec { depth_m, fronds: r.fronds.unwrap_or(8), canopy_m: 0.25 * depth_m, ..KelpSpec::default() }, r.seed, lod),
            None => grow(plant, r.seed, lod),
        })
        .collect();
    let high = raw[0].bounds()[1].y.max(0.01);
    let mut steps: Steps = list.iter().zip(&raw).map(|(s, m)| (s.0, bake(m, high, r.deep.is_some()))).collect();
    steps.push((UNSEEN[usize::from(r.deep.is_some())], Mesh::new()));
    steps
}

fn bake(m: &SeaMesh, high: f32, kelp: bool) -> Mesh {
    let vertices = m.vertices.iter().map(|v| {
        let up = (v.position[1] / high).clamp(0.0, 1.0);
        let [r, g, b, thin] = v.color;
        // the stem and the floats let no light through
        let solid = [Skin::Stem, Skin::Float, Skin::Chalk].iter().any(|s| *s as u8 == v.look[2] as u8);
        Vertex {
            pos: v.position,
            normal: v.normal,
            uv: [1.0, 0.0],
            color: [r, g, b, 1.0],
            mat: mat::LEAF,
            aux: if solid { 0.0 } else { thin.clamp(0.02, 1.0) },
            // it swings from its foot; a tuft of grass moves less far than a rope of kelp
            wind: up * if kelp { 1.0 } else { 0.25 },
            ao: 0.55 + 0.45 * up.sqrt(),
        }
    });
    Mesh { vertices: vertices.collect(), indices: m.indices.clone() }
}

/// The kelp for `deep` metres of water, and how much it is stretched to end under the surface.
/// `None` where it is too shallow.
#[must_use]
pub fn kelp_for(deep: f32) -> Option<(&'static str, f32)> {
    const GROWN: [(&str, f32); 5] = [("kelp_5", 5.5), ("kelp_8", 8.0), ("kelp_11", 11.5), ("kelp_16", 16.0), ("kelp_22", 22.0)];
    let to = deep - UNDER;
    let off = |d: f32| (to / d).ln().abs();
    (to > 4.0).then(|| GROWN.into_iter().min_by(|a, b| off(a.1).total_cmp(&off(b.1))).map(|(n, d)| (n, to / d)))?
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_math::Vec3;

    #[test]
    fn sea_plants_grow_lighter_with_distance_and_kelp_stays_under() {
        let all = all();
        for (name, steps) in &all {
            let tris: Vec<usize> = steps.iter().map(|s| s.1.triangle_count()).collect();
            let hi = steps[0].1.bounds().1;
            eprintln!("{name:14} {:5.2} m {tris:?}", hi.y);
            assert!(tris.windows(2).all(|w| w[1] * 2 < w[0]) && tris[0] < 80_000 && tris[2] < 2_000, "{name}: {tris:?}");
            assert!(steps.iter().all(|s| s.1.vertices.iter().all(|v| Vec3::from(v.pos).is_finite() && Vec3::from(v.normal).is_finite())), "{name}");
        }
        assert!(kelp_for(4.0).is_none());
        for deep in [5.0, 7.0, 10.0, 14.0, 19.0, 24.0] {
            let (name, by) = kelp_for(deep).unwrap();
            assert!((0.75..1.35).contains(&by), "{deep} m: {name} stretched {by}");
            let top = all[name][0].1.bounds().1.y * by;
            assert!(top < deep && top > deep - 1.2, "{deep} m: {name} ends at {top}");
        }
    }
}
