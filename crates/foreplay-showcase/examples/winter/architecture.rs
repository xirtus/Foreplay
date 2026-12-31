// SPDX-License-Identifier: GPL-3.0-only
//! Adapt the vernacular showcase's Polyamour log cabin to the winter gallery.
//! Keep each construction piece separate when reducing its detail. Welding
//! nearby shingles or opposite courses of logs erases the gaps between them.
use super::{BarkSite, Mesh, Value, Vec3, json};
use foreplay_polyamour::{
    building_model::{ModelShape, Stuff},
    woods_cabin::{CabinSpec, cabin_on},
};
use matsynth::solid::{At, Face, Matter, look};
use std::collections::{BTreeMap, BTreeSet};

struct Lod {
    vertices: Vec<usize>,
    indices: Vec<u32>,
}

fn reduce(shape: &ModelShape) -> Lod {
    let mesh = &shape.lods.last().unwrap().mesh;
    let lo = shape.lo.as_vec3();
    let size = (shape.hi - shape.lo).as_vec3().max(Vec3::splat(0.0001));
    // Preserve the thickness of a shake even below the detail pitch. Choose
    // the most exposed original vertex in each cell to retain the silhouette.
    let bins = match shape.stuff {
        Stuff::Bark => Vec3::new((size.x / 0.3).ceil(), 3., 3.),
        Stuff::Granite => Vec3::splat(2.),
        Stuff::Timber | Stuff::Mortar => size.ceil(),
        _ => Vec3::splat(6.),
    }
    .max(Vec3::ONE);
    let mut cells = BTreeMap::new();
    let mut kept = Vec::new();
    let mut remap = Vec::with_capacity(mesh.vertices.len());
    for (i, v) in mesh.vertices.iter().enumerate() {
        let uvw = (Vec3::from(v.pos) - lo) / size;
        let key = (uvw * bins).round().as_ivec3().to_array();
        let distance = (uvw - Vec3::splat(0.5)).length_squared();
        let (slot, best) = cells.entry(key).or_insert_with(|| {
            kept.push(i);
            (kept.len() - 1, distance)
        });
        if distance > *best {
            kept[*slot] = i;
            *best = distance;
        }
        remap.push(*slot as u32);
    }
    let mut indices = Vec::new();
    let mut seen = BTreeSet::new();
    for face in mesh.indices.chunks_exact(3) {
        let [a, b, c] = [face[0], face[1], face[2]].map(|v| remap[v as usize]);
        let mut key = [a, b, c];
        key.sort_unstable();
        if a == b || b == c || a == c || !seen.insert(key) {
            continue;
        }
        let [u, v, w] = key.map(|k| Vec3::from(mesh.vertices[kept[k as usize]].pos));
        if (v - u).cross(w - u).length_squared() > 1e-14 {
            indices.extend([a, b, c]);
        }
    }
    Lod {
        vertices: kept,
        indices,
    }
}

pub(super) fn cabin(site: BarkSite) -> Value {
    // The terrain already has a porch with four playable steps. Pin the door
    // to its centreline and keep the generated floor flush with the deck.
    let spec = CabinSpec {
        porch: 0.,
        ..Default::default()
    };
    let model = cabin_on(&spec, &|_, _| -0.54).expect("Polyamour woods cabin");
    let floor = model.storeys[0].elevation as f32;
    let shift = Vec3::new(spec.length as f32 * 0.12, -floor, 0.);
    let lods: Vec<_> = model.shapes.iter().map(reduce).collect();
    let mut mesh = Mesh::default();
    let mut group = Vec::new();
    for piece in &model.pieces {
        let shape = &model.shapes[piece.shape as usize];
        let lod = &lods[piece.shape as usize];
        if lod.indices.is_empty() {
            continue;
        }
        // Roof boards, ridge caps and individual split shakes have their
        // original local Y axis tilted with the pitch of the roof.
        let roof = shape.stuff == Stuff::Timber && (0.60..0.94).contains(&piece.m[1][1]);
        let (id, matter) = match shape.stuff {
            Stuff::Timber if roof => (3, Matter::Pine),
            Stuff::Timber | Stuff::Bark => (0, Matter::Pine),
            Stuff::Granite => (1, Matter::Granite),
            Stuff::Mortar => (1, Matter::Mortar),
            Stuff::Glass => (2, Matter::Stone),
            Stuff::CastIron | Stuff::WroughtIron => (4, Matter::MillSteel),
            Stuff::Terracotta => (5, Matter::Brick),
            _ => (5, Matter::Stone),
        };
        let half = ((shape.hi - shape.lo) * 0.5).as_vec3();
        let mid = ((shape.hi + shape.lo) * 0.5).as_vec3();
        let base = group.len() as u32;
        for &i in &lod.vertices {
            let v = shape.lods.last().unwrap().mesh.vertices[i];
            let local = Vec3::from(v.pos);
            let p = Vec3::from(
                piece
                    .m
                    .map(|[x, y, z, w]| Vec3::new(x, y, z).dot(local) + w),
            ) + shift;
            let near_ground = (1. - p.y / 0.65).clamp(0., 1.);
            let mut c = if id == 2 {
                Vec3::new(1., 0.55, 0.14)
            } else {
                let at = At {
                    p: (local - mid).to_array(),
                    n: v.normal,
                    half: half.to_array(),
                    seed: piece.seed,
                    px: 0.012,
                    face: if id == 0 { Face::Sawn } else { Face::Finished },
                    wet: site.moisture * near_ground * 0.52,
                    wear: site.weathering * 0.72,
                    burn: if shape.stuff == Stuff::Mortar {
                        piece.tint
                    } else {
                        0.
                    },
                    ..Default::default()
                };
                Vec3::from(look(matter, &at).albedo)
            };
            if shape.stuff == Stuff::Bark {
                let end = v.normal[0].abs();
                c *= 0.45 + 0.35 * end;
            }
            if roof {
                let load = 0.78 + 0.16 * (piece.seed % 251) as f32 / 250.;
                c = c.lerp(Vec3::new(0.76, 0.85, 0.96), load);
            }
            mesh.push(p, c.clamp(Vec3::ZERO, Vec3::ONE));
            group.push(id);
        }
        mesh.tri.extend(lod.indices.iter().map(|&i| base + i));
    }
    let mut result = mesh.export();
    result["group"] = json!(group);
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cabin_preserves_windows_roof_and_joinery_within_the_gallery_budget() {
        let mesh = cabin(BarkSite::default());
        let labels = mesh["group"].as_array().unwrap();
        let triangles = mesh["tri"].as_array().unwrap();
        assert_eq!(mesh["pos"].as_array().unwrap().len(), labels.len() * 3);
        for kind in 0..=5 {
            assert!(labels.iter().any(|v| v == kind));
        }
        assert!(triangles.len() / 3 < 70000);
        let mut seen = BTreeSet::new();
        for t in triangles.chunks_exact(3) {
            let mut face = [0, 1, 2].map(|i| t[i].as_u64().unwrap() as usize);
            assert!(face.iter().all(|&k| labels[k] == labels[face[0]]));
            face.sort_unstable();
            assert!(face[0] < face[1] && face[1] < face[2] && seen.insert(face));
        }
    }
}
