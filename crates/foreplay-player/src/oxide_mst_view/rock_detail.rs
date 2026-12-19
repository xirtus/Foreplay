// SPDX-License-Identifier: MPL-2.0
//! Render-only gravel and mineral growth for Oxide's Starter Cavern.

use super::{Chamber, SCREE, chamber_floor, chamber_fold, chamber_rise};
use crate::oxide_mst_view::scene_art::{
    empty_mesh, end_section, hash, insert_material_texture, material, surface_noise,
};
use crate::oxide_mst_view::{
    DecodedMap, MstInstanceJson, MstLightJson, MstMapJson, MstMaterialDefJson, OxideArchive,
    ParsedFpmMesh,
};
use bevy_math::{IVec2, Mat4, Vec2, Vec3, Vec3Swizzles};
use foreplay_core::sdf_caves::SdfField;
use std::{f32::consts::TAU, sync::Arc};

pub(in crate::oxide_mst_view) const CAVE_DETAIL_ID: u32 = 0x4f57_0001;
pub(super) const SCREE_NORMAL: &str = "oxide/scree/normal";
pub(super) const SCREE_ORM: &str = "oxide/scree/orm";
const SCREE_RESOLUTION: usize = 512;
const COBBLE: &str = "Oxide Cavern Gravel";
const COBBLE_COLOR: &str = "oxide/scree/cobble";
const CRYSTAL: &str = "Oxide Cyan Quartz";
const CRYSTAL_COLOR: &str = "oxide/quartz/color";
const CRYSTAL_EMISSIVE: &str = "oxide/quartz/emissive";
const CAVE_DETAIL: &str = "Oxide Cavern Gravel and Quartz";
const CLUSTERS: [(Vec2, f32); 3] = [
    (Vec2::new(44.2, 298.6), 1.42),
    (Vec2::new(43.8, 305.1), 1.50),
    (Vec2::new(51.1, 297.1), 1.32),
];

pub(in crate::oxide_mst_view) fn dress_chamber(archive: &mut OxideArchive, map: &mut MstMapJson) {
    let Some(chamber) = map
        .instances
        .iter()
        .find(|inst| inst.mesh_name == "SM_Cave_Part_01" && inst.mesh_id != 2)
    else {
        return;
    };
    let origin = Vec3::from_array(chamber.world_pos);
    let mut gravel = material(COBBLE_COLOR, 0.78, false);
    gravel.normal = Some(SCREE_NORMAL.into());
    archive.materials.insert(COBBLE.into(), gravel);
    archive.materials.insert(CRYSTAL.into(), crystal_material());
    crystal_textures(&mut archive.generated_textures);
    archive
        .fpm_cache
        .insert(CAVE_DETAIL_ID, Arc::new(detail_mesh(origin)));
    archive
        .mesh_materials
        .insert(CAVE_DETAIL_ID, vec![COBBLE.into(), CRYSTAL.into()]);
    map.instances.push(MstInstanceJson {
        matrix_fp: Mat4::from_translation(origin).to_cols_array_2d(),
        mesh_id: CAVE_DETAIL_ID,
        mesh_name: CAVE_DETAIL.into(),
        world_pos: origin.to_array(),
        role: "dressing".into(),
        actor_name: String::new(),
        material_overrides: None,
    });

    // Set restrained local reflection cues on the existing copy of the art
    // map. The authored map and its gameplay lights remain independent.
    for (point, height) in CLUSTERS {
        map.lights.push(MstLightJson {
            name: "Oxide Quartz Accent".into(),
            light_type: "PointLight".into(),
            color: [0.06, 0.59, 1.0],
            intensity: 10.0,
            direction_fp: [0.0; 3],
            world_pos: (ground(point) + Vec3::Y * (height * 0.60)).to_array(),
            radius_m: Some(4.0),
        });
    }
}

fn ground(p: Vec2) -> Vec3 {
    let z = p.y - 300.0;
    let y = chamber_floor(p.x, z, chamber_fold(p.x, z), chamber_rise(p.x));
    Vec3::new(p.x, y, p.y)
}

fn crystal_material() -> MstMaterialDefJson {
    MstMaterialDefJson {
        emissive: Some(CRYSTAL_EMISSIVE.into()),
        emissive_color: [0.20, 0.43, 0.45],
        ..material(CRYSTAL_COLOR, 0.23, false)
    }
}

fn crystal_textures(textures: &mut DecodedMap) {
    insert_material_texture(textures, CRYSTAL_COLOR, true, 128, |u, v| {
        let p = Vec2::new(u, v);
        let grain = surface_noise(p, 43, 5);
        let clouds = surface_noise(p, 9, 16);
        let band = (v * 53.0 + 3.2 * grain).sin() * 0.5 + 0.5;
        let clean = (v * 2.3).clamp(0.0, 1.0);
        let value = (0.19 + clouds * 0.59 + band * 0.22) * (0.28 + clean * 0.72);
        [
            (13.0 + value * 42.0) as u8,
            (49.0 + value * 156.0) as u8,
            (67.0 + value * 168.0) as u8,
            255,
        ]
    });
    insert_material_texture(textures, CRYSTAL_EMISSIVE, true, 128, |u, v| {
        let cloud = surface_noise(Vec2::new(u, v), 11, 19);
        let band = ((v * 27.0 + cloud * 1.8).sin() * 0.5 + 0.5).powi(3);
        let upward = (v * 1.65 - 0.28).clamp(0.0, 1.0);
        let scale = upward * (0.31 + cloud * 0.47 + band * 0.22);
        [
            (10.0 * scale) as u8,
            (186.0 * scale) as u8,
            (246.0 * scale) as u8,
            255,
        ]
    });
}

struct GritCell {
    center: Vec2,
    radius: f32,
    aspect: f32,
    axis: Vec2,
    angularity: f32,
    tone: f32,
}

pub(super) fn scree_textures(textures: &mut DecodedMap) {
    // Tileable centimetre-scale aggregate. Derive the normals from metre
    // heights and use the same cell boundary for color and cavity darkening.
    const GRID: i32 = 37;
    const N: usize = SCREE_RESOLUTION;
    let mut cells = Vec::with_capacity((GRID * GRID) as usize);
    for y in 0..GRID {
        for x in 0..GRID {
            let seed = (y * GRID + x) as u32 * 19 + 43;
            let angle = TAU * hash(seed + 5);
            cells.push(GritCell {
                center: Vec2::new(0.14 + 0.72 * hash(seed), 0.14 + 0.72 * hash(seed + 1)),
                radius: 0.24 + 0.38 * hash(seed + 2),
                aspect: 0.72 + 1.07 * hash(seed + 3),
                axis: Vec2::new(angle.cos(), angle.sin()),
                angularity: 0.31 + 0.61 * hash(seed + 6),
                tone: hash(seed + 4),
            });
        }
    }
    let mut albedo = Vec::with_capacity(N * N * 4);
    let mut heights = Vec::with_capacity(N * N);
    let mut orm = Vec::with_capacity(N * N * 4);
    for y in 0..N {
        for x in 0..N {
            let uv = (Vec2::new(x as f32, y as f32) + Vec2::splat(0.5)) / N as f32;
            let silt = surface_noise(uv, 7, 8);
            let drift = surface_noise(uv, 15, 21);
            let chip = surface_noise(uv, 103, 123);
            let fines = surface_noise(uv, 207, 211);
            let p = uv * GRID as f32 + Vec2::new(drift - 0.5, silt - 0.5) * 1.38;
            let cell = p.floor().as_ivec2();
            let mut nearest = f32::INFINITY;
            let mut tone = 0.0;
            let mut peak: f32 = 0.0;
            for oy in -1..=1 {
                for ox in -1..=1 {
                    let neighbor = cell + IVec2::new(ox, oy);
                    let idx = neighbor.y.rem_euclid(GRID) * GRID + neighbor.x.rem_euclid(GRID);
                    let grain = &cells[idx as usize];
                    let delta = p - neighbor.as_vec2() - grain.center;
                    let aligned = Vec2::new(
                        delta.dot(grain.axis),
                        delta.perp_dot(grain.axis) * grain.aspect,
                    );
                    let angular = aligned.abs().max_element();
                    let footprint =
                        aligned.length() + (angular - aligned.length()) * grain.angularity;
                    let r = footprint / grain.radius * (1.07 - 0.30 * drift);
                    if r < nearest {
                        nearest = r;
                        tone = grain.tone;
                    }
                    let facet = (0.92 - r * r - 0.31 * aligned.y / grain.radius).clamp(0.0, 0.77);
                    peak = peak.max(facet * (0.003 + 0.0042 * grain.tone));
                }
            }

            let gravel = ((1.12 - nearest) * 2.6).clamp(0.0, 1.0);
            let contact = (1.0 - (nearest - 0.96).abs() * 4.0).max(0.0) * drift;
            // Mix gravel and fine chips rather than drawing a bright contour
            // at every cell boundary. The path and margins read at distance.
            heights.push(peak + chip.powi(2) * 0.0026 + fines * 0.0011);
            let value = 56.0
                + silt * 31.0
                + drift * 16.0
                + chip * 18.0
                + fines * 14.0
                + gravel * (8.0 + tone * 26.0)
                - contact * 9.0;
            albedo.extend([
                (value + 9.0 - drift * 6.0) as u8,
                (value + 1.0) as u8,
                (value - 10.0 + drift * 9.0) as u8,
                255,
            ]);
            orm.extend([
                (246.0 - contact * 63.0) as u8,
                (223.0 + fines * 19.0 - gravel * 35.0) as u8,
                0,
                255,
            ]);
        }
    }
    let mut normal = Vec::with_capacity(N * N * 4);
    let step_m = 1.0 / (N as f32 * 0.76);
    for y in 0..N {
        for x in 0..N {
            let h = |a: usize, b: usize| heights[(b % N) * N + a % N];
            let n = Vec3::new(
                h(x + N - 1, y) - h(x + 1, y),
                h(x, y + N - 1) - h(x, y + 1),
                2.0 * step_m,
            )
            .normalize();
            normal.extend([
                (127.5 + n.x * 127.5) as u8,
                (127.5 + n.y * 127.5) as u8,
                (127.5 + n.z * 127.5) as u8,
                255,
            ]);
        }
    }
    for (name, srgb, data) in [
        (SCREE, true, albedo),
        (SCREE_NORMAL, false, normal),
        (SCREE_ORM, false, orm),
    ] {
        textures.insert((name.into(), srgb), (N as u32, N as u32, data));
    }
    insert_material_texture(textures, COBBLE_COLOR, true, 256, |u, v| {
        let p = Vec2::new(u, v);
        let stone = surface_noise(p, 17, 11) * 0.76 + surface_noise(p, 65, 51) * 0.24;
        let contact = 0.54 + 0.46 * v.sqrt();
        let value = (70.0 + 52.0 * stone) * contact;
        [(value + 4.0) as u8, value as u8, (value - 6.0) as u8, 255]
    });
}

fn detail_mesh(origin: Vec3) -> ParsedFpmMesh {
    let mut mesh = empty_mesh();
    // One jittered candidate per cell. Coherent fields gather stones in
    // drifts and grade the center of the path toward smaller clasts.
    for row in 0..66 {
        for col in 0..80 {
            let seed = (row * 80 + col) as u32 * 29 + 151;
            let point = Vec2::new(
                20.5 + (col as f32 + hash(seed)) * 0.34,
                294.0 + (row as f32 + hash(seed + 1)) * 0.34,
            );
            let base = ground(point);
            if Chamber.sample(base + Vec3::Y * 0.62) <= 0.56 {
                continue;
            }
            let drift = surface_noise(point * 0.030, 7, 9) * 0.74
                + surface_noise(point * 0.053, 11, 13) * 0.26;
            let lane_z = 309.0 - (point.x - 26.7) * 0.24;
            let lane = ((point.y - lane_z).abs() / 3.5).clamp(0.0, 1.0);
            if hash(seed + 2) > 0.31 + drift * 0.47 + lane * 0.14 {
                continue;
            }
            let radius =
                (0.029 + 0.155 * hash(seed + 3).powi(3)) * (0.76 + 0.27 * lane + 0.21 * drift);
            pebble(&mut mesh, base - origin, radius, seed);
        }
    }
    end_section(&mut mesh, 0);

    let quartz_start = mesh.indices.len();
    for (index, (point, height)) in CLUSTERS.into_iter().enumerate() {
        let base = ground(point);
        let direction = Vec2::new(-1.0, if index == 1 { -0.6 } else { 0.6 }).normalize();
        for member in 0..17 {
            let seed = (index * 173 + member * 47 + 237) as u32;
            let angle = TAU * hash(seed);
            let spread = Vec2::new(angle.cos(), angle.sin());
            let reach = if member == 0 {
                0.0
            } else {
                0.16 + 0.9 * hash(seed + 1).sqrt()
            };
            // Larger central growth bends into the open vault. Smaller
            // shards fan outward from the rock seam at the base.
            let relative_height = if member == 0 {
                1.0
            } else {
                0.13 + 0.74 * hash(seed + 2).powf(1.7)
            };
            let foot = ground(base.xz() + spread * reach);
            if Chamber.sample(foot + Vec3::Y * 0.62) < 0.45 {
                continue;
            }
            let tilt = direction * 0.17 + spread * 0.54 * reach;
            let axis = Vec3::new(tilt.x, 1.0, tilt.y).normalize();
            quartz(
                &mut mesh,
                foot - origin - Vec3::Y * 0.055,
                axis,
                height * relative_height,
                seed,
            );
        }
    }
    end_section(&mut mesh, quartz_start);
    mesh
}

fn pebble(mesh: &mut ParsedFpmMesh, base: Vec3, radius: f32, seed: u32) {
    let phase = hash(seed + 4) * TAU;
    let phase_s = phase.sin();
    let phase_c = phase.cos();
    let thin = 0.61 + hash(seed + 5) * 0.39;
    let height = radius * (0.24 + 0.30 * hash(seed + 6));
    let tint = hash(seed + 7);
    let tip_offset = (hash(seed + 10) - 0.52) * 0.68;
    let crown = 0.38 + hash(seed + 11) * 0.39;
    let first = mesh.positions.len() as u32;
    for (level, profile, v) in [
        (-0.024, 0.73, 0.0),
        (0.44 * height, 1.0, 0.52),
        (height, crown, 0.91),
    ] {
        for side in 0..6 {
            let theta = TAU * side as f32 / 6.0;
            let shape = profile * (0.83 + 0.32 * hash(seed + side * 17 + 9));
            let a = shape * theta.cos() + v * tip_offset;
            let b = shape * theta.sin() * thin;
            let x = a * phase_c - b * phase_s;
            let z = a * phase_s + b * phase_c;
            let y = level + radius * 0.14 * (a - b);
            let normal = Vec3::new(x * 0.72, 0.36 + v * 0.74, z * 0.72 / thin).normalize();
            mesh.positions
                .push((base + Vec3::new(x * radius, y, z * radius)).to_array());
            mesh.normals.push(normal.to_array());
            mesh.uvs.push([tint + side as f32 * 0.077, v]);
        }
    }

    for side in 0..6 {
        let next = (side + 1) % 6;
        for layer in 0..2 {
            let a = first + layer * 6;
            mesh.indices.extend([
                a + side,
                a + 6 + side,
                a + 6 + next,
                a + side,
                a + 6 + next,
                a + next,
            ]);
        }
    }
    for k in 1..5 {
        mesh.indices
            .extend([first + 12, first + 13 + k, first + 12 + k]);
    }
}

fn quartz(mesh: &mut ParsedFpmMesh, base: Vec3, axis: Vec3, length: f32, seed: u32) {
    let tangent = axis.cross(Vec3::X).normalize();
    let bitangent = tangent.cross(axis);
    let radius = length * (0.095 + 0.065 * hash(seed + 3));
    let angle = TAU * hash(seed + 4);
    let rim = |i: usize, y: f32, scale: f32| {
        let phase = TAU * i as f32 / 6.0 + angle;
        let point = tangent * phase.cos() + bitangent * phase.sin();
        let shape = 0.82 + hash(seed + (i % 6) as u32 * 41 + 5) * 0.25;
        base + axis * (length * y) + point * (radius * scale * shape)
    };
    let tip = base + axis * length + tangent * (radius * (hash(seed + 6) - 0.5) * 0.6);
    for side in 0..6 {
        let (u, v) = (side as f32 / 6.0, (side + 1) as f32 / 6.0);
        let shoulder = 0.64 + 0.17 * hash(seed + side as u32 * 13 + 7);
        let next_shoulder = 0.64 + 0.17 * hash(seed + ((side + 1) % 6) as u32 * 13 + 7);
        let a = rim(side, 0.0, 0.68);
        let b = rim(side + 1, 0.0, 0.68);
        let c = rim(side + 1, next_shoulder, 1.0);
        let d = rim(side, shoulder, 1.0);
        facet(
            mesh,
            [(a, [u, 0.0]), (d, [u, shoulder]), (c, [v, next_shoulder])],
        );
        facet(
            mesh,
            [(a, [u, 0.0]), (c, [v, next_shoulder]), (b, [v, 0.0])],
        );
        facet(
            mesh,
            [
                (d, [u, shoulder]),
                (tip, [(u + v) * 0.5, 1.0]),
                (c, [v, next_shoulder]),
            ],
        );
    }
}

fn facet(mesh: &mut ParsedFpmMesh, [(a, at), (b, bt), (c, ct)]: [(Vec3, [f32; 2]); 3]) {
    let n = (b - a).cross(c - a).normalize().to_array();
    for (p, uv) in [(a, at), (b, bt), (c, ct)] {
        mesh.indices.push(mesh.positions.len() as u32);
        mesh.positions.push(p.to_array());
        mesh.normals.push(n);
        mesh.uvs.push(uv);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cavern_dressing_stays_grounded_and_within_geometry_budget() {
        let origin = Vec3::new(19.4, 17.216, 295.764);
        let mesh = detail_mesh(origin);
        assert!(mesh.col_tris.is_empty());
        assert_eq!(mesh.sections.len(), 2);
        let pebbles = mesh.sections[0].index_range.len() / (3 * 28);
        let crystals = mesh.sections[1].index_range.len() / (3 * 18);
        eprintln!(
            "Starter Cavern detail: {pebbles} pebbles, {crystals} crystals, {} triangles",
            mesh.indices.len() / 3
        );
        assert!((200..=3300).contains(&pebbles));
        assert!((30..=51).contains(&crystals));
        assert!(mesh.indices.len() / 3 < 93_500);
        assert_eq!(mesh.positions.len(), mesh.normals.len());
        assert_eq!(mesh.positions.len(), mesh.uvs.len());
        assert!(mesh.positions.iter().flatten().all(|v| v.is_finite()));
        assert!(
            mesh.normals
                .iter()
                .all(|&p| Vec3::from_array(p).is_normalized())
        );
        for (slot, max_raise) in [(0, 0.19), (1, 1.60)] {
            let indices = &mesh.indices[mesh.sections[slot].index_range.clone()];
            for &i in indices {
                let p = Vec3::from_array(mesh.positions[i as usize]) + origin;
                let rise = p.y - ground(p.xz()).y;
                assert!((-0.32..max_raise).contains(&rise), "{p:?} [{slot}] {rise}");
            }
            for triangle in indices.chunks_exact(3) {
                let [a, b, c] = [triangle[0], triangle[1], triangle[2]]
                    .map(|v| Vec3::from_array(mesh.positions[v as usize]));
                assert!((b - a).cross(c - a).length_squared() > 1e-14);
            }
        }
    }
}
