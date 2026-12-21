// SPDX-License-Identifier: MPL-2.0
//! Contact geometry keeps the source terrain seams while resolving snow relief.

use super::{Mesh, Rect, Vertex, mix_vertex};
use serde::Serialize;

pub(super) const MAX_PITCH_M: f32 = 0.014;

#[derive(Clone, Copy, Debug, Serialize)]
pub(crate) struct RefinementReceipt {
    pub source_triangles: usize,
    pub patch_triangles: usize,
    pub transition_triangles: usize,
    pub submitted_triangles: usize,
    pub max_spacing_m: f32,
}

pub(super) fn refine(
    mesh: &mut Mesh,
    [xs, zs]: [&[f32]; 2],
    region: Rect,
    needs_detail: impl Fn(Rect) -> bool,
) -> Option<RefinementReceipt> {
    let overlaps = |axis: &[f32], min: f32, max: f32| {
        let end = axis.partition_point(|&p| p < max).min(axis.len() - 1);
        let start = axis
            .partition_point(|&p| p <= min)
            .saturating_sub(1)
            .min(end);
        start..end
    };
    let columns = overlaps(xs, region.min.x, region.max.x);
    let rows = overlaps(zs, region.min.y, region.max.y);
    if columns.is_empty() || rows.is_empty() {
        return None;
    }
    let spans = |axis: &[f32], i: usize| ((axis[i + 1] - axis[i]) / MAX_PITCH_M).ceil() as usize;
    let inside = |x: usize, z: usize| {
        columns.contains(&x)
            && rows.contains(&z)
            && needs_detail(Rect {
                min: bevy_math::Vec2::new(xs[x], zs[z]),
                max: bevy_math::Vec2::new(xs[x + 1], zs[z + 1]),
            })
    };
    let source_triangles = mesh.indices.len() / 3;
    let mut receipt = RefinementReceipt {
        source_triangles,
        patch_triangles: 0,
        transition_triangles: 0,
        submitted_triangles: source_triangles,
        max_spacing_m: 0.0,
    };
    let width = xs.len();
    let mesh_columns = width - 1;
    let original = std::mem::take(&mut mesh.indices);
    mesh.indices.reserve(original.len());
    let changed_columns = columns.start.saturating_sub(1)..(columns.end + 1).min(mesh_columns);
    let changed_rows = rows.start.saturating_sub(1)..(rows.end + 1).min(zs.len() - 1);
    for z in 0..zs.len() - 1 {
        let row = z * mesh_columns * 6;
        if !changed_rows.contains(&z) {
            mesh.indices
                .extend_from_slice(&original[row..row + mesh_columns * 6]);
            continue;
        }
        mesh.indices
            .extend_from_slice(&original[row..row + changed_columns.start * 6]);
        for x in changed_columns.clone() {
            let a = z * width + x;
            let corners = [a, a + 1, a + width, a + width + 1];
            let quad = corners.map(|i| mesh.vertices[i]);
            let [nx, nz] = [spans(xs, x), spans(zs, z)];
            if inside(x, z) {
                dense_quad(mesh, quad, nx, nz);
                receipt.patch_triangles += 2 * nx * nz;
                let dx = (xs[x + 1] - xs[x]) / nx as f32;
                let dz = (zs[z + 1] - zs[z]) / nz as f32;
                receipt.max_spacing_m = receipt.max_spacing_m.max(dx.max(dz));
                continue;
            }
            // Counter-clockwise in world space. Both sides of a shared edge
            // calculate subdivisions from the same edge length and endpoints.
            let edges = [
                if x > 0 && inside(x - 1, z) { nz } else { 1 },
                if inside(x, z + 1) { nx } else { 1 },
                if inside(x + 1, z) { nz } else { 1 },
                if z > 0 && inside(x, z - 1) { nx } else { 1 },
            ];
            if edges == [1; 4] {
                let [a, b, c, d] = corners.map(|index| index as u32);
                mesh.indices.extend([a, c, b, b, c, d]);
            } else {
                transition_quad(mesh, quad, edges);
                receipt.transition_triangles += edges.into_iter().sum::<usize>();
            }
        }
        mesh.indices
            .extend_from_slice(&original[row + changed_columns.end * 6..row + mesh_columns * 6]);
    }
    receipt.submitted_triangles = mesh.indices.len() / 3;
    (receipt.patch_triangles > 0).then_some(receipt)
}

fn along(a: Vertex, b: Vertex, i: usize, n: usize) -> Vertex {
    match i {
        0 => a,
        i if i == n => b,
        _ => mix_vertex(a, b, i as f32 / n as f32),
    }
}

fn dense_quad(mesh: &mut Mesh, [a, b, c, d]: [Vertex; 4], nx: usize, nz: usize) {
    let base = mesh.vertices.len() as u32;
    let stride = nx as u32 + 1;
    for z in 0..=nz {
        for x in 0..=nx {
            let u = x as f32 / nx as f32;
            let v = z as f32 / nz as f32;
            let vertex = match (x, z) {
                (_, 0) => along(a, b, x, nx),
                (0, _) => along(a, c, z, nz),
                (_, z) if z == nz => along(c, d, x, nx),
                (x, _) if x == nx => along(b, d, z, nz),
                _ if u + v <= 1.0 => mix_vertex(mix_vertex(b, c, v / (u + v)), a, 1.0 - u - v),
                _ => {
                    let t = 2.0 - u - v;
                    mix_vertex(d, mix_vertex(c, b, (1.0 - v) / t), t)
                }
            };
            mesh.vertices.push(vertex);
            if x < nx && z < nz {
                let i = base + stride * z as u32 + x as u32;
                mesh.indices
                    .extend([i, i + stride, i + 1, i + 1, i + stride, i + stride + 1]);
            }
        }
    }
}

fn transition_quad(mesh: &mut Mesh, [a, b, c, d]: [Vertex; 4], edges: [usize; 4]) {
    let center = mesh.vertices.len() as u32;
    mesh.vertices.push(mix_vertex(b, c, 0.5));
    for (edge, ((first, last), count)) in [(a, c), (c, d), (b, d), (a, b)]
        .into_iter()
        .zip(edges)
        .enumerate()
    {
        for step in 0..count {
            let i = if edge < 2 { step } else { count - step };
            mesh.vertices.push(along(first, last, i, count));
        }
    }
    let count = edges.into_iter().sum::<usize>() as u32;
    for i in 0..count {
        mesh.indices
            .extend([center, center + 1 + i, center + 1 + (i + 1) % count]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_math::{Vec2, Vec3};
    use std::collections::HashMap;

    #[test]
    fn refinement_has_no_t_junctions_and_preserves_projected_area() {
        let x = [0.0, 0.07, 0.12, 0.16, 0.25];
        let z = [0.0, 0.05, 0.09, 0.14, 0.21];
        let vertices = z
            .iter()
            .flat_map(|&z| {
                x.iter()
                    .map(move |&x| Vertex::new(Vec3::new(x, x * z, z), Vec3::Y, [1.0; 3], 60))
            })
            .collect();
        let indices = (0..4)
            .flat_map(|z| {
                (0..4).flat_map(move |x| {
                    let a = 5 * z + x;
                    [a, a + 5, a + 1, a + 1, a + 5, a + 6]
                })
            })
            .collect();
        let mut mesh = Mesh { vertices, indices };
        let receipt = refine(
            &mut mesh,
            [&x, &z],
            Rect {
                min: Vec2::new(0.07, 0.05),
                max: Vec2::new(0.16, 0.14),
            },
            |_| true,
        )
        .unwrap();
        assert_eq!(receipt.patch_triangles, 2 * 7 * 7);
        assert!(receipt.transition_triangles > 0);
        assert!(receipt.max_spacing_m <= MAX_PITCH_M + 1.0e-7);
        let key = |p: [f32; 3]| [p[0], p[2]].map(|x| (x * 1.0e6).round() as i32);
        let mut edges = HashMap::new();
        let mut area = 0.0;
        for tri in mesh.indices.chunks_exact(3) {
            let [a, b, c] = [tri[0], tri[1], tri[2]].map(|i| mesh.vertices[i as usize].position);
            let signed = (Vec3::from_array(b) - Vec3::from_array(a))
                .cross(Vec3::from_array(c) - Vec3::from_array(a))
                .y;
            assert!(signed > 0.0);
            area += 0.5 * signed;
            for (a, b) in [(a, b), (b, c), (c, a)] {
                let mut edge = [key(a), key(b)];
                edge.sort();
                *edges.entry(edge).or_insert(0) += 1;
            }
        }
        assert!((area - 0.25 * 0.21).abs() < 1.0e-6, "{area}");
        for ([a, b], count) in edges {
            let boundary = (a[0] == b[0] && [0, 250_000].contains(&a[0]))
                || (a[1] == b[1] && [0, 210_000].contains(&a[1]));
            assert_eq!(count, if boundary { 1 } else { 2 }, "{a:?} {b:?}");
        }
    }
}
