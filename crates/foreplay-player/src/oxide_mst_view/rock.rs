// SPDX-License-Identifier: MPL-2.0
//! Oxide's render-only slate kit. Coordinates in the chamber field are metres
//! in island space. The player still queries the independent collision cache.

use super::{DecodedMap, MstInstanceJson, MstMaterialDefJson, ParsedFpmMesh, scene_art};
use bevy_math::{Vec2, Vec3};
use foreplay_core::sdf_caves::{SdfField, extract_surface_nets_chunk};
use scene_art::{hash, surface_noise as noise};
use std::f32::consts::TAU;

#[path = "rock_detail.rs"]
mod detail;
pub(super) use detail::CAVE_DETAIL_ID;
pub(super) use detail::dress_chamber;

pub(super) const MATERIAL: &str = "Oxide_SplitSlate";
pub(super) const CAVE_FLOOR: &str = "Oxide_CavernScree";
const ALBEDO: &str = "oxide/slate/color";
const NORMAL: &str = "oxide/slate/normal";
const ORM: &str = "oxide/slate/orm";
const SCREE: &str = "oxide/scree/color";

pub(super) fn material() -> MstMaterialDefJson {
    MstMaterialDefJson {
        normal: Some(NORMAL.into()),
        orm: Some(ORM.into()),
        ..scene_art::material(ALBEDO, 0.78, false)
    }
}

pub(super) fn floor_material() -> MstMaterialDefJson {
    MstMaterialDefJson {
        normal: Some(detail::SCREE_NORMAL.into()),
        orm: Some(detail::SCREE_ORM.into()),
        ..scene_art::material(SCREE, 0.94, false)
    }
}

pub(super) fn textures() -> DecodedMap {
    const N: usize = 512;
    let mut height = vec![0.0; N * N];
    let mut albedo = Vec::with_capacity(N * N * 4);
    let mut orm = Vec::with_capacity(N * N * 4);
    for (i, h) in height.iter_mut().enumerate() {
        let p = Vec2::new((i % N) as f32, (i / N) as f32) / N as f32;
        let broad = noise(p, 4, 5);
        let q = p + Vec2::new(0.0, broad * 0.06 + noise(p, 13, 19) * 0.008);
        let bed = noise(q, 15, 62);
        let spall = noise(q, 41, 98);
        let grit = noise(q, 191, 227);
        let lamina = (q.y * 31.0 + noise(q, 11, 17) * 0.60).rem_euclid(1.0);
        let seam = (1.0 - lamina.min(1.0 - lamina) * 10.0).max(0.0);
        let seam = seam * seam * (0.18 + 0.82 * bed);
        let fracture = (1.0
            - ((q.x * 11.0 + q.y * 3.0 + 1.45 * noise(q, 13, 19)).rem_euclid(1.0) - 0.5).abs()
                * 12.5)
            .max(0.0)
            * spall;
        let damp = (0.79 - broad * 1.33).max(0.0);
        let moss = ((noise(p, 7, 8) + damp * 0.35 + grit * 0.22 - 1.08) * 2.2).clamp(0.0, 0.55);
        // Heights are in metres. Derive normals at the world scale of the wall
        // projection and let the finer relief catch glancing light.
        *h = 0.028 * broad + 0.012 * bed + 0.012 * spall + 0.0028 * grit
            - 0.016 * seam
            - 0.021 * fracture;
        let l = 56.0 + broad * 32.0 + bed * 24.0 + spall * 19.0 + grit * 10.0
            - seam * 23.0
            - fracture * 27.0
            - damp * 19.0;
        albedo.extend_from_slice(&[
            (l + 5.0 - moss * 21.0) as u8,
            (l + 3.0 - moss * 6.0) as u8,
            (l - 2.0 - moss * 49.0) as u8,
            255,
        ]);
        orm.extend_from_slice(&[
            (250.0 - seam * 56.0 - fracture * 71.0) as u8,
            (199.0 + spall * 32.0 - damp * 49.0) as u8,
            0,
            255,
        ]);
    }
    let mut normal = Vec::with_capacity(N * N * 4);
    for y in 0..N {
        for x in 0..N {
            let at = |a: usize, b: usize| height[(b % N) * N + a % N];
            let n = Vec3::new(
                (at(x + N - 1, y) - at(x + 1, y)) * (N as f32 * 0.29 * 0.5),
                (at(x, y + N - 1) - at(x, y + 1)) * (N as f32 * 0.22 * 0.5),
                1.0,
            )
            .normalize();
            normal.extend_from_slice(&[
                (127.5 + n.x * 127.5) as u8,
                (127.5 + n.y * 127.5) as u8,
                (127.5 + n.z * 127.5) as u8,
                255,
            ]);
        }
    }
    let mut maps: DecodedMap = [
        (ALBEDO, true, albedo),
        (NORMAL, false, normal),
        (ORM, false, orm),
    ]
    .into_iter()
    .map(|(key, srgb, pixels)| ((key.to_owned(), srgb), (N as u32, N as u32, pixels)))
    .collect();
    detail::scree_textures(&mut maps);
    maps
}

struct Chamber;

fn chamber_fold(x: f32, z: f32) -> f32 {
    (x * 0.73 + z * 0.28).sin() + (z * 0.86 - x * 0.13).cos()
}

fn chamber_rise(x: f32) -> f32 {
    ((x - 47.0) * 0.23).clamp(0.0, 2.0)
}

fn chamber_floor(x: f32, z: f32, fold: f32, rise: f32) -> f32 {
    17.61 + rise + fold * 0.045 + (x * 3.7 + z * 2.3).cos() * 0.026
}

fn bedding(x: f32, y: f32, z: f32) -> f32 {
    y + x * 0.063 - z * 0.037 + (x * 0.61 + z * 0.19).sin() * 0.19
}

impl SdfField for Chamber {
    fn sample(&self, p: Vec3) -> f32 {
        // Overlapping galleries preserve the torch approach and rear chest
        // alcove. The east opening continues beyond the field to the tunnel.
        let x = p.x;
        let z = p.z - 300.0;
        let hall = |cx: f32, cz: f32, a: f32, b: f32| {
            let d = Vec2::new((x - cx).abs() - a, (z - cz).abs() - b);
            4.0 - d.max(Vec2::ZERO).length() - d.max_element().min(0.0)
        };
        let clear = hall(32.5, 4.6, 10.8, 7.0)
            .max(hall(30.5, 22.5, 3.2, 7.5))
            .max(hall(51.0, -0.8, 6.0, 0.8));
        let fold = chamber_fold(x, z);
        let bed = bedding(x, p.y, z);
        let lamina = (bed * 1.12 + (z * 0.68).sin() * 0.13).rem_euclid(1.0);
        let undercut = (1.0 - (lamina - 0.30).abs() * 7.5).max(0.0);
        let split = (bed * 2.5).sin() * (0.30 + 0.13 * fold)
            + undercut * (0.16 + 0.26 * (x * 0.47 - z * 0.62).sin());
        let rise = chamber_rise(x);
        let floor = chamber_floor(x, z, fold, rise);
        let roof = 21.5 + rise + clear.clamp(0.0, 8.0) * 0.60 + fold * 0.42;
        // Two oblique joint sets break the vault into blocks. Joints
        // recede into the roof, with a shallow bevel on the exposed lips.
        let u = x * 0.24 + z * 0.11 + (z * 0.53).sin() * 0.12;
        let v = z * 0.31 - x * 0.09 + (x * 0.47).sin() * 0.13;
        let blend = |a: f32| {
            let w = ((a.rem_euclid(1.0) - 0.27) / 0.46).clamp(0.0, 1.0);
            w * w * (3.0 - 2.0 * w)
        };
        let u0 = u - 0.5;
        let v0 = v - 0.5;
        let i = u0.floor() as i32;
        let j = v0.floor() as i32;
        let plate = |i: i32, j: i32| hash((i as u32).wrapping_mul(739) ^ j as u32);
        let row = |j| plate(i, j) + blend(u0) * (plate(i + 1, j) - plate(i, j));
        let block = row(j) + blend(v0) * (row(j + 1) - row(j));
        let joint = |t: f32, width: f32| {
            let f = t.rem_euclid(1.0);
            let a = (1.0 - f.min(1.0 - f) / width).clamp(0.0, 1.0);
            a * a * (3.0 - 2.0 * a)
        };
        let chipped = (x * 2.4 + z * 1.5).sin() * (z * 2.0 - x * 0.51).cos();
        let splinter = (x * 0.49 - z * 1.28 + block * 2.1).sin();
        let chipped_edge = (x * 5.3 + z * 2.7 + 0.57 * splinter).sin() * (z * 4.2 - x * 2.4).sin();
        let relief = (block - 0.78) * 1.20
            + joint(u, 0.21) * (0.38 + block * 0.46)
            + joint(v, 0.19) * (0.57 - block * 0.29)
            + chipped * 0.24
            + splinter * 0.22
            + chipped_edge * 0.072;
        let vault = (roof + relief).max(21.1 + rise);
        let wall = clear + fold * 0.43 + split - (p.y - 21.0 - rise).max(0.0) * 0.38;
        wall.min(vault - p.y).min(p.y - floor)
    }
}

// Bake dominant-axis projection once. Share vertices within each projection,
// splitting at corners so a face never interpolates between two UV planes.
fn chamber(origin: Vec3) -> ParsedFpmMesh {
    let shell = extract_surface_nets_chunk(
        Vec3::new(12.0, 16.0, 286.0),
        [144, 45, 167],
        0.3125,
        &Chamber,
    );
    let mut out = scene_art::empty_mesh();
    let mut remap = vec![[None; 4]; shell.positions.len()];
    let mut floor_indices = Vec::new();
    for tri in shell.indices.chunks_exact(3) {
        let [a, b, c] = [tri[0], tri[1], tri[2]].map(|i| shell.positions[i as usize]);
        let n = (b - a).cross(c - a).normalize_or_zero();
        // The floor has an isotropic aggregate texture. Keep bedding parallel
        // on adjoining wall projections, so courses do not shift at corners.
        let midpoint = (a + b + c) / 3.0;
        let rising_floor = 17.61 + ((midpoint.x - 47.0) * 0.23).clamp(0.0, 2.0);
        let axis = if n.y > 0.72 && midpoint.y - rising_floor < 0.40 {
            3
        } else {
            n.abs().max_position()
        };
        for &i in tri {
            let i = i as usize;
            let v = *remap[i][axis].get_or_insert_with(|| {
                let p = shell.positions[i];
                let bed = bedding(p.x, p.y, p.z - 300.0);
                let uv = match axis {
                    0 => Vec2::new((p.z - 300.0) * 0.29, bed * 0.22),
                    1 => Vec2::new(p.x, p.z - 300.0) * 0.34,
                    2 => Vec2::new(p.x * 0.29, bed * 0.22),
                    _ => Vec2::new(p.x, p.z - 300.0) * 0.76,
                };
                out.positions.push((p - origin).to_array());
                out.normals.push(shell.normals[i].to_array());
                out.uvs.push(uv.to_array());
                (out.positions.len() - 1) as u32
            });
            if axis == 3 {
                floor_indices.push(v);
            } else {
                out.indices.push(v);
            }
        }
    }
    // Fractured ledges, projecting from the wall, and a broken scree apron.
    for (i, (x, y, z, w, h, d)) in [
        (18.2, 19.2, 307.0, 2.2, 2.0, 5.0),
        (19.4, 21.3, 306.4, 3.1, 0.85, 4.3),
        (20.0, 18.0, 313.6, 2.8, 1.3, 2.4),
        (40.3, 20.3, 316.8, 2.3, 1.25, 2.0),
        (39.2, 21.8, 315.7, 3.3, 0.78, 3.2),
        (46.8, 19.1, 307.6, 1.9, 2.4, 3.2),
        (45.9, 21.5, 307.0, 2.4, 0.62, 3.6),
        (34.0, 20.7, 291.9, 5.2, 2.4, 2.0),
        (23.0, 18.5, 321.2, 2.3, 1.5, 4.2),
        (36.7, 18.3, 326.0, 1.9, 1.2, 3.2),
    ]
    .into_iter()
    .enumerate()
    {
        let center = Vec3::new(x, y, z) - origin;
        let extent = Vec3::new(w, h, d);
        let seed = i as u32 * 11 + 1;
        let split = (hash(seed) - 0.5) * 0.19 + 0.37;
        if w > d {
            ledge(
                &mut out,
                center - Vec3::X * (w * split),
                extent * Vec3::new(1.0 - split, 1.0, 0.86),
                seed,
            );
            ledge(
                &mut out,
                center + Vec3::X * (w * (1.0 - split)),
                extent * Vec3::new(split, 0.64, 0.97),
                seed + 1,
            );
        } else {
            ledge(
                &mut out,
                center - Vec3::Z * (d * split),
                extent * Vec3::new(0.86, 1.0, 1.0 - split),
                seed,
            );
            ledge(
                &mut out,
                center + Vec3::Z * (d * (1.0 - split)),
                extent * Vec3::new(0.97, 0.64, split),
                seed + 1,
            );
        }
    }
    for i in 0..115 {
        let t = hash(5 * i + 1);
        let r = 0.05 + 0.34 * t * t * t;
        let (x, z) = [(21.0, 311.0), (44.8, 306.0), (29.7, 304.6), (35.6, 321.7)][i as usize % 4];
        let p = Vec3::new(
            x + hash(i * 5 + 2) * 2.8 - 1.4,
            17.61,
            z + hash(i * 5 + 3) * 4.4 - 2.2,
        );
        boulder(
            &mut out,
            p - origin,
            Vec3::new(1.2, 0.64, 0.83) * r,
            5 * i + 4,
            7,
        );
    }
    scene_art::end_section(&mut out, 0);
    let floor_start = out.indices.len();
    out.indices.extend(floor_indices);
    scene_art::end_section(&mut out, floor_start);
    out
}

// Broad bedding planes meet short, asymmetric fracture faces. Each ledge
// closes as a single wedge, with a pinched seam on only part of its rim.
fn ledge(out: &mut ParsedFpmMesh, center: Vec3, extent: Vec3, seed: u32) {
    let outline = [
        Vec2::new(-0.87, -0.58),
        Vec2::new(-0.89, 0.28),
        Vec2::new(-0.48, 0.83),
        Vec2::new(-0.07, 0.92),
        Vec2::new(0.39, 0.90),
        Vec2::new(0.89, 0.37),
        Vec2::new(0.93, -0.16),
        Vec2::new(0.81, -0.51),
        Vec2::new(0.27, -0.87),
    ];
    let tilt = Vec2::new(
        (hash(seed * 29) - 0.5) * 0.58,
        (hash(seed * 31) - 0.5) * 0.57,
    );
    let angle = (hash(seed * 101) - 0.5) * 1.46;
    let (sin, cos) = angle.sin_cos();
    let vertex = |i: usize, bed: usize| {
        let v = outline[i];
        let chip = hash(seed * 379 + i as u32 * 19);
        let notch = (chip - 0.36).max(0.0);
        let (height, rim, offset) = match bed {
            0 => (-0.82, 0.66 + chip * 0.16, -0.12),
            1 => (-0.40 + chip * 0.23, 0.99 - notch * 0.51, -0.05),
            2 => (0.13 - chip * 0.31, 0.93 - notch * 0.18, 0.07),
            _ => (0.62 + chip * 0.14, 0.79 + chip * 0.21, 0.08),
        };
        let p = Vec2::new(v.x * cos - v.y * sin, v.x * sin + v.y * cos) * rim
            + Vec2::new(offset, -offset * 0.56);
        center + extent * Vec3::new(p.x, height + tilt.dot(p), p.y)
    };
    let mut face = |a, b, c| rock_face(out, a, b, c);
    for i in 1..outline.len() - 1 {
        face(vertex(0, 0), vertex(i + 1, 0), vertex(i, 0));
    }
    let ridge = center
        + extent
            * Vec3::new(
                (hash(seed * 61) - 0.5) * 0.42,
                0.78 + hash(seed * 67) * 0.12,
                (hash(seed * 73) - 0.5) * 0.45,
            );
    for i in 0..outline.len() {
        let next = (i + 1) % outline.len();
        face(ridge, vertex(i, 3), vertex(next, 3));
        for bed in 0..3 {
            let (a, b, c, d) = (
                vertex(i, bed),
                vertex(next, bed),
                vertex(next, bed + 1),
                vertex(i, bed + 1),
            );
            face(a, b, c);
            face(a, c, d);
        }
    }
}

fn rock_face(out: &mut ParsedFpmMesh, a: Vec3, b: Vec3, c: Vec3) {
    let n = (b - a).cross(c - a).normalize();
    let axis = n.abs().max_position();
    for p in [a, b, c] {
        let uv = match axis {
            0 => Vec2::new(p.z, p.y),
            1 => Vec2::new(p.x, p.z),
            _ => Vec2::new(p.x, p.y),
        };
        out.indices.push(out.positions.len() as u32);
        out.positions.push(p.to_array());
        out.normals.push(n.to_array());
        out.uvs.push((uv * 0.46).to_array());
    }
}

// Oblique beds with a recessed joint between two lips. Rubble omits the
// internal layers so a pebble only costs 42 triangles.
fn boulder(out: &mut ParsedFpmMesh, center: Vec3, extent: Vec3, seed: u32, sides: u32) {
    let layers: &[(f32, f32)] = if sides < 10 {
        &[(-0.88, 0.69), (-0.1, 1.0), (0.7, 0.77)]
    } else {
        &[
            (-0.87, 0.68),
            (-0.55, 0.99),
            (-0.22, 0.94),
            (-0.12, 0.73),
            (-0.04, 0.98),
            (0.29, 0.92),
            (0.36, 0.8),
            (0.46, 0.87),
            (0.75, 0.78),
            (0.88, 0.59),
        ]
    };
    let phase = TAU * hash(seed);
    let ring = |i: u32, j: usize| {
        let (h, r) = layers[j];
        let angle = TAU * (i % sides) as f32 / sides as f32 + phase;
        let (s, c) = angle.sin_cos();
        let chip = hash(117 * seed + (i % sides) * 31);
        let joint = hash(21 * seed + (i % sides) * 17 + j as u32 * 577);
        let radius = r * (0.73 + chip * 0.24 + 0.14 * (3.0 * angle + phase).sin() + joint * 0.14);
        let skew = 0.085 * (phase + h * 4.0).cos();
        let p = Vec3::new(
            c * radius + skew,
            h + 0.15 * s + 0.06 * c + (joint - 0.5) * 0.09,
            s * radius,
        );
        center + extent * p.clamp(Vec3::NEG_ONE, Vec3::ONE)
    };
    let mut face = |a, b, c| rock_face(out, a, b, c);
    let last = layers.len() - 1;
    for i in 0..sides {
        face(center - Vec3::Y * extent.y, ring(i, 0), ring(i + 1, 0));
        face(
            center + Vec3::Y * extent.y,
            ring(i + 1, last),
            ring(i, last),
        );
        for j in 0..last {
            let (a, b, c, d) = (
                ring(i, j),
                ring(i, j + 1),
                ring(i + 1, j + 1),
                ring(i + 1, j),
            );
            face(a, b, c);
            face(a, c, d);
        }
    }
}

pub(super) fn mesh(inst: &MstInstanceJson, min: Vec3, max: Vec3) -> Option<ParsedFpmMesh> {
    let id = inst.mesh_id;
    let mut out = match id {
        2 if inst.mesh_name == "SM_Cave_Part_01" => chamber(Vec3::from_array(inst.world_pos)),
        7 | 12..=18 | 45..=48 | 55..=58 | 60..=65 => {
            let mut out = scene_art::empty_mesh();
            let center = (min + max) * 0.5;
            let extent = (max - min) * 0.5;
            if !extent.is_finite() || extent.min_element() < 0.0001 {
                return None;
            }
            if id == 7 {
                for i in 0..68 {
                    let seed = 0x067d + i * 7;
                    let angle = TAU * hash(seed);
                    let distance = hash(seed + 1).sqrt();
                    let size = 0.065 + 0.26 * hash(seed + 2).powi(2);
                    let position = Vec3::new(
                        center.x + angle.cos() * distance * extent.x * 0.66,
                        min.y + size * 0.45,
                        center.z + angle.sin() * distance * extent.z * 0.57,
                    );
                    boulder(
                        &mut out,
                        position,
                        Vec3::new(1.4, 0.46, 0.92) * size,
                        seed + 3,
                        7,
                    );
                }
            } else if matches!(id, 56 | 57 | 61..=65) {
                // Shore and scree slots are clusters, never a solid slab
                // spanning the entire bank.
                for i in 0..36 {
                    let seed = id * 1000 + i * 7;
                    let r = 0.04 + hash(seed).powi(3) * 0.18;
                    let size = Vec3::new(r, (r * 4.0).min(0.96), r * 0.84);
                    let offset =
                        Vec3::new(hash(seed + 1) * 2.0 - 1.0, -0.2, hash(seed + 2) * 2.0 - 1.0);
                    boulder(
                        &mut out,
                        center + extent * (Vec3::ONE - size) * offset,
                        extent * size,
                        seed + 3,
                        9,
                    );
                }
            } else {
                boulder(&mut out, center, extent, id, 16);
            }
            out
        }
        _ => return None,
    };
    if out.sections.is_empty() {
        scene_art::end_section(&mut out, 0);
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chamber_clears_playable_landmarks() {
        for (x, z) in [
            (26.74, 308.95),
            (33.43, 303.91),
            (35.05, 301.47),
            (27.05, 328.38),
            (46.16, 302.25),
            (56.94, 295.67),
        ] {
            for y in [18.2, 19.0, 20.0] {
                let p = Vec3::new(x, y + ((x - 47.0) * 0.23_f32).clamp(0.0, 2.0), z);
                assert!(Chamber.sample(p) > 0.15, "blocked at {p:?}");
            }
        }
    }

    #[test]
    fn rock_kit_is_finite_and_render_only() {
        let origin = Vec3::new(19.4, 17.216, 295.764);
        let shell = chamber(origin);
        // Leave only the east edge open, where the next tunnel takes over.
        for &v in &shell.positions {
            let p = Vec3::from_array(v) + origin;
            assert!(p.x > 12.45 && (286.45..337.75).contains(&p.z));
            assert!((16.45..28.6).contains(&p.y));
        }
        assert!(shell.col_tris.is_empty());
        assert!((10_000..100_000).contains(&(shell.indices.len() / 3)));
        assert_eq!(shell.positions.len(), shell.uvs.len());
        assert_eq!(shell.positions.len(), shell.normals.len());
        assert!(
            shell
                .indices
                .iter()
                .all(|&i| (i as usize) < shell.positions.len())
        );
        assert!(
            shell
                .normals
                .iter()
                .all(|&n| Vec3::from_array(n).is_normalized())
        );
        assert!(shell.uvs.iter().flatten().all(|v| v.is_finite()));
        assert_eq!(shell.sections.len(), 2);
        let floor = shell.sections[1].index_range.clone();
        assert!(floor.len() >= 1000);
        assert!(shell.indices[floor].iter().all(|&i| {
            let position = Vec3::from_array(shell.positions[i as usize]) + origin;
            position.y < 21.0
        }));
    }

    #[test]
    fn slate_maps_are_complete_and_nonmetallic() {
        let maps = textures();
        let def = material();
        for key in [
            (def.albedo.unwrap(), true),
            (def.normal.unwrap(), false),
            (def.orm.unwrap(), false),
            (floor_material().albedo.unwrap(), true),
        ] {
            let (w, h, bytes) = &maps[&key];
            assert_eq!(bytes.len(), (w * h * 4) as usize);
            if key.0 == ORM {
                assert!(bytes.chunks_exact(4).all(|c| c[2] == 0 && c[1] > 70));
            }
        }
    }
}
