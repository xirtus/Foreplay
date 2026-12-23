// SPDX-License-Identifier: MPL-2.0
//! Trees grown by Flora: broadleaf street trees (hornbeams standing in for the city's planes and
//! ficus) and the parks' conifers (Flora's pine, whose flat umbrella crown is close to the
//! wind-shaped Monterey pines and cypresses of Golden Gate Park).

use bevy_math::{DVec3, Vec3};
use foreplay_flora::grow::{TreeModel, grow};
use foreplay_flora::hornbeam::{HornbeamLod, HornbeamSurface, grow_hornbeam};
use foreplay_flora::species::{FERN, PINE, REDWOOD, Species};
use foreplay_flora::splat::{f16_to_f32, oct_decode_cpu};
use foreplay_ir::flora_recipe::FloraRecipe;
use foreplay_tessera_scatter::{ScatterLod, ScatterPrototype, ScatterVertex};

use crate::ground::Ground;
use crate::house::Scene;
use crate::mat;

fn own(i: u32) -> f32 {
    let h = i.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let h = ((h >> ((h >> 28) + 4)) ^ h).wrapping_mul(277_803_737);
    ((h >> 22) ^ h) as f32 / u32::MAX as f32
}

/// Leaf cards in three levels: every second leaf, every fourth grown larger, every tenth larger.
fn leaf_levels(leaves: &[(Vec3, Vec3, Vec3, f32, f32)], middle: f32) -> Vec<ScatterLod> {
    let set = |every: usize, grow: f32| {
        let (mut vs, mut ix) = (Vec::new(), Vec::new());
        for (i, &(base, axis, normal, len, width)) in leaves.iter().enumerate().filter(|(i, _)| own(*i as u32 * 7 + 1) * every as f32 <= 1.0) {
            let across = axis.cross(normal).normalize_or(Vec3::X);
            let (len, w) = (len * grow, width * grow * 0.5);
            let n = vs.len() as u32;
            let round = (base - Vec3::Y * middle).normalize_or(Vec3::Y);
            let up = if normal.dot(round) < 0.0 { -normal } else { normal };
            let nrm = (up * 0.7 + round * 0.6 + Vec3::Y * 0.15).normalize();
            let aux = 0.7 + 0.3 * own(i as u32 + 9);
            let v = |p: Vec3, uv: [f32; 2]| ScatterVertex { pos: p.to_array(), normal: nrm.to_array(), uv, aux };
            vs.push(v(base, [0.5, 0.0]));
            vs.push(v(base + axis * len * 0.42 + across * w + up * len * 0.05, [1.0, 0.4]));
            vs.push(v(base + axis * len, [0.5, 1.0]));
            vs.push(v(base + axis * len * 0.42 - across * w + up * len * 0.05, [0.0, 0.4]));
            ix.extend([n, n + 1, n + 2, n, n + 2, n + 3]);
        }
        (vs, ix)
    };
    [(2usize, 2.0f32, 430.0f32), (4, 2.7, 150.0), (10, 4.0, 0.0)]
        .map(|(every, grow, min_px)| {
            let (vertices, indices) = set(every, grow);
            ScatterLod { vertices, indices, min_px }
        })
        .into_iter()
        // a plant with few leaves (a fern) keeps its finer levels only, the last one drawn from afar
        .filter(|l| !l.indices.is_empty())
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .enumerate()
        .map(|(i, mut l)| {
            if i == 0 {
                l.min_px = 0.0;
            }
            l
        })
        .rev()
        .collect()
}

/// Fern fronds as leaflets: each frond arches out along its axis and droops at the tip, with
/// pairs of slim pinnae shrinking towards the tip (sword fern); three levels with fewer pairs.
fn frond_levels(leaves: &[(Vec3, Vec3, Vec3, f32, f32)]) -> Vec<ScatterLod> {
    let set = |pairs: usize, min_px: f32| {
        let (mut vertices, mut indices) = (Vec::new(), Vec::new());
        for (i, &(base, axis, normal, len, width)) in leaves.iter().enumerate() {
            let axis = (axis + Vec3::Y * 0.35).normalize_or(Vec3::Y);
            let across = axis.cross(normal).normalize_or(Vec3::X);
            let at = |t: f32| base + axis * len * t - Vec3::Y * len * 0.42 * t * t;
            let aux = 0.7 + 0.3 * own(i as u32 + 9);
            for k in 0..pairs {
                let t = 0.12 + 0.86 * (k as f32 + 0.5) / pairs as f32;
                let p = at(t);
                let along = (at(t + 0.02) - at(t - 0.02)).normalize_or(axis);
                let up = along.cross(across).normalize_or(Vec3::Y);
                let up = if up.y < 0.0 { -up } else { up };
                let pl = width * 0.55 * (1.0 - t).powf(0.6) * (0.75 + 0.25 * (t * 3.0).min(1.0));
                let pw = pl * 0.2;
                for side in [-1.0f32, 1.0] {
                    let out = across * side;
                    let n = vertices.len() as u32;
                    let nrm = (up * 0.85 + out * 0.15 + Vec3::Y * 0.2).normalize();
                    let v = |q: Vec3, uv: [f32; 2]| ScatterVertex { pos: q.to_array(), normal: nrm.to_array(), uv, aux };
                    let tip = p + out * pl + along * pl * 0.35 - Vec3::Y * pl * 0.12;
                    vertices.push(v(p, [0.0, 0.5]));
                    vertices.push(v(p + out * pl * 0.45 + along * (pw + pl * 0.12), [0.45, 1.0]));
                    vertices.push(v(tip, [1.0, 0.5]));
                    vertices.push(v(p + out * pl * 0.5 + along * pl * 0.1 - along * pw * 0.6, [0.5, 0.0]));
                    indices.extend([n, n + 1, n + 2, n, n + 2, n + 3]);
                }
            }
        }
        ScatterLod { vertices, indices, min_px }
    };
    vec![set(16, 260.0), set(8, 80.0), set(4, 0.0)]
}

fn hornbeams(s: &mut Scene) -> Result<Vec<[u32; 2]>, Box<dyn std::error::Error>> {
    let mut kinds = Vec::new();
    for seed in [1337u64, 77, 4242] {
        let tree = grow_hornbeam(&FloraRecipe { height_m: 11.0, crown_radius_m: 4.5, wind: [0.2, 0.0, 0.1], ..FloraRecipe::hornbeam(seed) })?;
        let wood = tree.mesh(HornbeamLod::Far);
        let (mut vs, mut ix) = (Vec::new(), Vec::new());
        let mut map = std::collections::HashMap::new();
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
        if ix.is_empty() {
            // a fern has no wood: a speck stands in for it, out of sight under the fronds
            let v = |p: [f32; 3]| ScatterVertex { pos: p, normal: [0.0, 1.0, 0.0], uv: [0.0, 0.0], aux: 0.0 };
            vs = vec![v([0.0, 0.01, 0.0]), v([0.01, 0.01, 0.0]), v([0.0, 0.01, 0.01])];
            ix = vec![0, 2, 1];
        }
        s.protos.push(ScatterPrototype { lods: vec![ScatterLod { vertices: vs, indices: ix, min_px: 0.0 }], material: mat::BARK, two_sided: false });
        let bark = s.protos.len() as u32 - 1;
        let leaves: Vec<_> = tree.leaves.iter().map(|l| (l.base, l.axis, l.normal, l.length_m, l.width_m)).collect();
        s.protos.push(ScatterPrototype { lods: leaf_levels(&leaves, 7.0), material: mat::LEAF, two_sided: true });
        kinds.push([bark, s.protos.len() as u32 - 1]);
    }
    Ok(kinds)
}

fn conifers(s: &mut Scene, sp: &Species, seeds: &[u64], leaf: u32) -> Vec<[u32; 2]> {
    let mut kinds = Vec::new();
    for &seed in seeds {
        let t: TreeModel = grow(sp, seed);
        let n = t.bark_counts[2].min(t.bark_index.len() as u32) as usize;
        let mut map = std::collections::HashMap::new();
        let (mut vs, mut ix) = (Vec::new(), Vec::new());
        for &i in &t.bark_index[..n - n % 3] {
            ix.push(*map.entry(i).or_insert_with(|| {
                let v = &t.bark[i as usize];
                let uv = [f16_to_f32(v.uv as u16), f16_to_f32((v.uv >> 16) as u16)];
                vs.push(ScatterVertex { pos: v.pos, normal: oct_decode_cpu(v.normal).to_array(), uv, aux: 0.0 });
                vs.len() as u32 - 1
            }));
        }
        if ix.is_empty() {
            // a fern has no wood: a speck stands in for it, out of sight under the fronds
            let v = |p: [f32; 3]| ScatterVertex { pos: p, normal: [0.0, 1.0, 0.0], uv: [0.0, 0.0], aux: 0.0 };
            vs = vec![v([0.0, 0.01, 0.0]), v([0.01, 0.01, 0.0]), v([0.0, 0.01, 0.01])];
            ix = vec![0, 2, 1];
        }
        s.protos.push(ScatterPrototype { lods: vec![ScatterLod { vertices: vs, indices: ix, min_px: 0.0 }], material: mat::BARK, two_sided: false });
        let bark = s.protos.len() as u32 - 1;
        let leaves: Vec<_> = t
            .leaves
            .iter()
            .map(|l| {
                let aspect = f32::from(((l.wind >> 16) & 0xff) as u8) / 127.0;
                let len = l.size * if leaf == mat::REDWOOD { 1.7 } else { 2.4 };
                (Vec3::from(l.pos), oct_decode_cpu(l.axis), oct_decode_cpu(l.normal), len, len * aspect.max(0.4))
            })
            .collect();
        let lods = if leaf == mat::FROND { frond_levels(&leaves) } else { leaf_levels(&leaves, t.height * 0.7) };
        s.protos.push(ScatterPrototype { lods, material: leaf, two_sided: true });
        kinds.push([bark, s.protos.len() as u32 - 1]);
    }
    kinds
}

/// Plants street trees and park trees on the ground.
pub fn plant(s: &mut Scene, g: &Ground, street: &[(f64, f64, f64)], park: &[(f64, f64, f64)], grove: &crate::park::Grove) -> Result<(), Box<dyn std::error::Error>> {
    let broad = hornbeams(s)?;
    let pines = conifers(s, &PINE, &[11, 23, 41], mat::NEEDLES);
    for (i, &(x, z, k)) in street.iter().enumerate() {
        for id in broad[i % broad.len()] {
            s.put(id, DVec3::new(x, g.survey_at(x, z) + 0.1, z), i as f64 * 1.9, DVec3::splat(k), 0.0);
        }
    }
    for (i, &(x, z, k)) in park.iter().enumerate() {
        let pine = own(i as u32 * 3 + 1) < 0.6;
        let kind = if pine { pines[i % pines.len()] } else { broad[i % broad.len()] };
        let k = if pine { k * 0.75 } else { k * 1.3 };
        for id in kind {
            s.put(id, DVec3::new(x, g.at(x, z) - 0.2, z), i as f64 * 2.3, DVec3::splat(k), if pine { 2.0 } else { 0.0 });
        }
    }
    // the AIDS Memorial Grove: coast redwoods down the dell, ferns under them
    let redwoods = conifers(s, &REDWOOD, &[5, 19, 33], mat::REDWOOD);
    for (i, &(x, z, k)) in grove.redwoods.iter().enumerate() {
        for id in redwoods[i % redwoods.len()] {
            s.put(id, DVec3::new(x, g.at(x, z) - 0.3, z), i as f64 * 2.1, DVec3::splat(k), 1.0);
        }
    }
    let ferns = conifers(s, &FERN, &[3, 8, 13, 21], mat::FROND);
    for (i, &(x, z, k)) in grove.ferns.iter().enumerate() {
        for id in ferns[i % ferns.len()] {
            s.put(id, DVec3::new(x, g.at(x, z) - 0.05, z), i as f64 * 1.3, DVec3::splat(k), 0.0);
        }
    }
    Ok(())
}
