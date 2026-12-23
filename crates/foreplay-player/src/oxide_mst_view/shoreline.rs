// SPDX-License-Identifier: MPL-2.0
//! Original surfacing for the Timber Camp beach and its long curved rock bank.

use super::scene_art::{empty_mesh, end_section, hash, material, surface_noise};
use super::{DecodedMap, MstMaterialDefJson, ParsedFpmMesh};
use bevy_math::{Vec2, Vec3, Vec3Swizzles};

pub(super) fn shape_falls_left_bank(terrain: &mut super::Heightfield) {
    // Stagger the banks and keep water between the smaller shelves at the
    // pool edge. These are terrain elevations shared by the renderer and collider.
    let shelves = [
        (Vec2::new(-61.5, 57.8), Vec2::new(5.4, 3.1), 0.96),
        (Vec2::new(-55.8, 60.4), Vec2::new(5.6, 3.6), 0.84),
        (Vec2::new(-52.6, 55.9), Vec2::new(3.8, 2.3), 0.60),
        (Vec2::new(-47.9, 57.9), Vec2::new(3.5, 2.2), 0.42),
    ];
    for iz in 0..terrain.height {
        let z = terrain.origin.z + iz as f32 * terrain.step_z;
        if !(53.5..64.5).contains(&z) {
            continue;
        }
        for ix in 0..terrain.width {
            let x = terrain.origin.x + ix as f32 * terrain.step_x;
            if !(-68.0..-44.0).contains(&x) {
                continue;
            }
            let p = Vec2::new(x, z);
            let mut rise = 0.0_f32;
            let mut weight = 0.0_f32;
            for (center, radius, height) in shelves {
                let q = (p - center) / radius;
                let edge = (1.0 - q.length_squared()).clamp(0.0, 1.0);
                let influence = edge * edge * (3.0 - 2.0 * edge);
                weight = weight.max(influence);
                rise = rise.max(influence * height);
            }
            let fractures = (surface_noise(p * 0.16, 8, 11) - 0.5) * 0.32;
            let height = &mut terrain.heights[iz * terrain.width + ix];
            *height += (rise + fractures * weight) * (1.7 - *height).clamp(0.0, 1.0);
        }
    }
}
use std::collections::BTreeMap;

pub(super) const BANK: &str = "Oxide Shore Weathered Sandstone";
pub(super) const SAND_SIDE: u32 = 512;
const BANK_ALBEDO: &str = "generated/oxide/waterworn-rock";
const BANK_NORMAL: &str = "generated/oxide/waterworn-rock-normal";
const BANK_ORM: &str = "generated/oxide/waterworn-rock-orm";

pub(super) fn bank_material() -> MstMaterialDefJson {
    MstMaterialDefJson {
        normal: Some(BANK_NORMAL.into()),
        orm: Some(BANK_ORM.into()),
        ..material(BANK_ALBEDO, 0.88, false)
    }
}

pub(super) fn textures() -> DecodedMap {
    const SIDE: usize = 512;
    let mut relief = vec![0.0; SIDE * SIDE];
    let mut color = Vec::with_capacity(SIDE * SIDE * 4);
    let mut orm = Vec::with_capacity(color.capacity());
    for (i, height) in relief.iter_mut().enumerate() {
        let p = Vec2::new((i % SIDE) as f32, (i / SIDE) as f32) / SIDE as f32;
        let deposit = surface_noise(p, 5, 7);
        let warp = surface_noise(p, 11, 8);
        let layer = surface_noise(p + Vec2::new(warp * 0.017, warp * 0.080), 9, 39);
        let chipping = surface_noise(p, 36, 45);
        let grains = surface_noise(p, 137, 163);
        let plane = (p.y * 16.0 + warp * 0.53 + chipping * 0.16).rem_euclid(1.0);
        let fissure = (1.0 - plane.min(1.0 - plane) * 11.0).max(0.0).powi(2) * layer;
        let damp = ((deposit - 0.43) * 1.8).clamp(0.0, 0.75);
        *height =
            deposit * 0.030 + layer * 0.013 + chipping * 0.009 + grains * 0.003 - fissure * 0.018;
        let light = 76.0 + deposit * 21.0 + layer * 15.0 + chipping * 13.0 + grains * 10.0
            - fissure * 22.0
            - damp * 14.0;
        color.extend_from_slice(&[light as u8, (light - 3.0) as u8, (light - 8.0) as u8, 255]);
        orm.extend_from_slice(&[
            (250.0 - fissure * 62.0) as u8,
            (205.0 + layer * 22.0 - damp * 48.0) as u8,
            0,
            255,
        ]);
    }
    let mut normal = Vec::with_capacity(color.capacity());
    for y in 0..SIDE {
        for x in 0..SIDE {
            let h = |u: usize, v: usize| relief[(v % SIDE) * SIDE + u % SIDE];
            let scale = SIDE as f32 * 0.59 * 0.5;
            let n = Vec3::new(
                (h(x + SIDE - 1, y) - h(x + 1, y)) * scale,
                (h(x, y + SIDE - 1) - h(x, y + 1)) * scale,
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
    [
        (BANK_ALBEDO, true, color),
        (BANK_NORMAL, false, normal),
        (BANK_ORM, false, orm),
    ]
    .into_iter()
    .map(|(path, srgb, bytes)| ((path.to_owned(), srgb), (SIDE as u32, SIDE as u32, bytes)))
    .collect()
}

pub(super) fn sand_maps() -> (Vec<u8>, Vec<u8>) {
    let side = SAND_SIDE as usize;
    let mut height = vec![0.0; side * side];
    let mut color = Vec::with_capacity(side * side * 4);
    for (i, h) in height.iter_mut().enumerate() {
        let p = Vec2::new((i % side) as f32, (i / side) as f32) / SAND_SIDE as f32;
        let cloud = surface_noise(p, 5, 7);
        let scatter = surface_noise(p, 49, 51);
        let grit = hash(i as u32 ^ 0x4fc2);
        let sorting = surface_noise(p + Vec2::splat(cloud * 0.036), 19, 28);
        let fleck = (grit - 0.95).max(0.0) * 10.0;
        *h = sorting * 0.13 + scatter * 0.29 + grit * 0.15;
        let light = 0.78 + cloud * 0.17 + scatter * 0.13 + (grit - 0.5) * 0.13 - fleck * 0.22;
        color.extend([153.0, 139.0, 115.0].map(|v| (v * light) as u8));
        color.push(255);
    }
    let mut normals = Vec::with_capacity(color.capacity());
    for y in 0..side {
        for x in 0..side {
            let h = |u: usize, v: usize| height[(v % side) * side + u % side];
            let n = Vec3::new(
                h(x + side - 1, y) - h(x + 1, y),
                h(x, y + side - 1) - h(x, y + 1),
                1.65,
            )
            .normalize();
            normals.extend(n.to_array().map(|v| (127.5 + v * 127.5) as u8));
            normals.push(255);
        }
    }
    (color, normals)
}

/// Fit a new surface to the reference footprint without spanning the inlet.
/// The footprint and vertical envelope come from projected source triangles.
pub(super) fn bank(
    source: &ParsedFpmMesh,
    min: Vec3,
    max: Vec3,
    scale: Vec3,
) -> Option<ParsedFpmMesh> {
    let step = 0.47 / scale.x.max(scale.z);
    let origin = min.xz();
    let cells = ((max - min).xz() / step).ceil().as_uvec2() + 1;
    let nx = cells.x as usize;
    let nz = cells.y as usize;
    if !(2..=512).contains(&nx) || !(2..=512).contains(&nz) {
        return None;
    }
    let mut heights = vec![f32::NEG_INFINITY; nx * nz];
    let cross = |v: Vec2, w: Vec2| v.perp_dot(w);
    for tri in source.indices.chunks_exact(3) {
        let v = |i: usize| Vec3::from_array(source.positions[tri[i] as usize]);
        let [a, b, c] = [v(0), v(1), v(2)];
        let lower = (((a.min(b).min(c).xz() - origin) / step)
            .ceil()
            .max(Vec2::ZERO))
        .as_uvec2();
        let upper = (((a.max(b).max(c).xz() - origin) / step)
            .floor()
            .max(Vec2::ZERO))
        .as_uvec2();
        let ab = b.xz() - a.xz();
        let ac = c.xz() - a.xz();
        let area = cross(ab, ac);
        if area.abs() < 0.00001 {
            continue;
        }
        for j in lower.y..=upper.y.min(cells.y - 1) {
            for i in lower.x..=upper.x.min(cells.x - 1) {
                let offset = origin + Vec2::new(i as f32, j as f32) * step - a.xz();
                let u = cross(offset, ac) / area;
                let v = cross(ab, offset) / area;
                if u >= -0.0001 && v >= -0.0001 && u + v <= 1.0001 {
                    let index = j as usize * nx + i as usize;
                    heights[index] = heights[index].max(a.y + (b.y - a.y) * u + (c.y - a.y) * v);
                }
            }
        }
    }
    let index = |i, j| j * nx + i;
    let mut out = empty_mesh();
    let mut verts = vec![None; heights.len()];
    let mut positions = vec![Vec3::ZERO; heights.len()];
    for j in 0..nz {
        for i in 0..nx {
            let id = index(i, j);
            if !heights[id].is_finite() {
                continue;
            }
            let p = origin + Vec2::new(i as f32, j as f32) * step;
            let meters = p * scale.xz();
            let weathering = surface_noise(meters * 0.061, 13, 12);
            let fractures = surface_noise(meters * 0.11, 23, 24);
            let pebble = surface_noise(meters * 0.23, 16, 17);
            let stratum = surface_noise(Vec2::new(meters.x * 0.075, meters.y * 0.14), 9, 12);
            let lip = ((stratum - 0.40) * 3.3).clamp(0.0, 1.0);
            let dy = ((weathering - 0.5) * 0.31
                + (lip - 0.5) * 0.23
                + (fractures - 0.5) * 0.17
                + (pebble - 0.5) * 0.06)
                / scale.y;
            let rough_edge = (fractures - 0.50) * 0.29;
            positions[id] = Vec3::new(
                p.x + rough_edge / scale.x,
                heights[id] + dy,
                p.y + rough_edge * 0.62 / scale.z,
            );
        }
    }
    for j in 0..nz {
        for i in 0..nx {
            let id = index(i, j);
            if !heights[id].is_finite() {
                continue;
            }
            let p = positions[id];
            let neighbor = |x, z| {
                let k = index(x, z);
                if heights[k].is_finite() {
                    positions[k]
                } else {
                    p
                }
            };
            let dx = neighbor((i + 1).min(nx - 1), j) - neighbor(i.saturating_sub(1), j);
            let dz = neighbor(i, (j + 1).min(nz - 1)) - neighbor(i, j.saturating_sub(1));
            let normal = dz.cross(dx).normalize_or(Vec3::Y);
            verts[id] = Some(out.positions.len() as u32);
            out.positions.push(p.to_array());
            out.normals.push(normal.to_array());
            out.uvs
                .push((p.xz() * scale.xz() * 0.59 + Vec2::splat(p.y * scale.y * 0.13)).to_array());
        }
    }
    for j in 0..nz - 1 {
        for i in 0..nx - 1 {
            let cell = [
                index(i, j),
                index(i, j + 1),
                index(i + 1, j + 1),
                index(i + 1, j),
            ];
            for tri in [[cell[0], cell[1], cell[2]], [cell[0], cell[2], cell[3]]] {
                if let [Some(a), Some(b), Some(c)] = tri.map(|k| verts[k]) {
                    out.indices.extend([a, b, c]);
                }
            }
        }
    }
    if out.indices.is_empty() {
        return None;
    }
    close_bank(&mut out, min, max, scale);
    end_section(&mut out, 0);
    Some(out)
}

fn close_bank(out: &mut ParsedFpmMesh, min: Vec3, max: Vec3, scale: Vec3) {
    // Build shared shoulder rings from the outline. Each ring curves or
    // recedes at a different rate where bedding planes are exposed.
    let mut edges = BTreeMap::new();
    for tri in out.indices.chunks_exact(3) {
        for (a, b) in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
            let edge = edges.entry((a.min(b), a.max(b))).or_insert((a, b, 0u8));
            edge.2 = edge.2.saturating_add(1);
        }
    }
    let boundary: Vec<_> = edges.into_values().filter(|(_, _, n)| *n == 1).collect();
    let mut outward = vec![(Vec2::ZERO, Vec2::ZERO); out.positions.len()];
    for &(a, b, _) in &boundary {
        let [u, v] = [a, b].map(|i| Vec3::from_array(out.positions[i as usize]).xz() * scale.xz());
        let edge = v - u;
        let n = Vec2::new(-edge.y, edge.x);
        for vertex in [a, b] {
            outward[vertex as usize].0 += n;
            outward[vertex as usize].1 = n;
        }
    }
    let side_start = out.indices.len();
    let mut rings = vec![[0; 5]; out.positions.len()];
    for (i, (average, edge)) in outward.into_iter().enumerate() {
        let Some(fallback) = edge.try_normalize() else {
            continue;
        };
        let n = average.normalize_or(fallback);
        let top = Vec3::from_array(out.positions[i]) * scale;
        let base_y = min.y * scale.y - 0.12;
        let depth = (top.y - base_y).max(0.05);
        let roll = (depth * 0.22).min(0.55);
        let warp = surface_noise(top.xz() * 0.106, 10, 9);
        let notch = surface_noise(top.xz() * 0.34, 7, 8);
        let bevel = roll * (0.40 + warp * 0.21);
        let rim = top - Vec3::new(n.x * bevel, bevel * 0.44, n.y * bevel);
        out.positions[i] = (rim / scale).to_array();
        rings[i][0] = i as u32;
        for (j, (t, inset)) in [
            (0.16, 0.13 + notch * 0.30),
            (0.42 + (warp - 0.5) * 0.17, 0.56 - notch * 0.27),
            (0.72 + (notch - 0.5) * 0.19, 0.29 + warp * 0.42),
            (1.0, 1.10 + notch * 0.52),
        ]
        .into_iter()
        .enumerate()
        {
            let planar = top.xz() - n * (inset * roll);
            let planar = planar.clamp(min.xz() * scale.xz(), max.xz() * scale.xz());
            let local = Vec3::new(planar.x, top.y - depth * t, planar.y) / scale;
            rings[i][j + 1] = out.positions.len() as u32;
            out.positions.push(local.to_array());
            out.normals.push([0.0; 3]);
            out.uvs.push([0.0; 2]);
        }
    }
    for (a, b, _) in boundary {
        for step in 0..4 {
            let [a0, a1] = [rings[a as usize][step], rings[a as usize][step + 1]];
            let [b0, b1] = [rings[b as usize][step], rings[b as usize][step + 1]];
            out.indices.extend([a0, a1, b1, a0, b1, b0]);
        }
    }
    let mut norm = vec![Vec3::ZERO; out.positions.len()];
    for tri in out.indices.chunks_exact(3) {
        let pos = |i| Vec3::from_array(out.positions[i as usize]);
        let face = (pos(tri[1]) - pos(tri[0])).cross(pos(tri[2]) - pos(tri[0]));
        for &vertex in tri {
            norm[vertex as usize] += face;
        }
    }
    for (target, n) in out.normals.iter_mut().zip(norm) {
        *target = n.normalize_or(Vec3::Y).to_array();
    }
    // Keep an undistorted rock projection along the nearly vertical shoulder.
    // Duplicate only the side vertices on projection changes for intact UVs.
    let mut projection = BTreeMap::new();
    for index in (side_start..out.indices.len()).step_by(3) {
        let tri = [
            out.indices[index],
            out.indices[index + 1],
            out.indices[index + 2],
        ];
        let p = tri.map(|i| Vec3::from_array(out.positions[i as usize]) * scale);
        let face = (p[1] - p[0]).cross(p[2] - p[0]);
        let project_z = face.x.abs() > face.z.abs();
        for (j, vertex) in tri.into_iter().enumerate() {
            out.indices[index + j] = *projection.entry((vertex, project_z)).or_insert_with(|| {
                let new = out.positions.len() as u32;
                let src = vertex as usize;
                out.positions.push(out.positions[src]);
                out.normals.push(out.normals[src]);
                let horizontal = if project_z { p[j].z } else { p[j].x };
                out.uvs.push([horizontal * 0.47, p[j].y * 0.41]);
                new
            });
        }
    }
}
