// SPDX-License-Identifier: MPL-2.0
//! Surface extraction for the bounded Rainline snow ledge and its rigid pieces.

use super::{Mesh, Vertex, snow_impact};
use bevy_math::{IVec3, Vec3};
use foreplay_core::sdf_caves::{SdfField, extract_surface_nets_shell};

const MAX_SAMPLES: usize = 96 * 1024;
const AIR: f32 = 0.5;

struct SnowField {
    size: [usize; 3],
    pitch_m: f32,
    samples: Vec<f32>,
}

impl SnowField {
    fn index(&self, x: usize, y: usize, z: usize) -> usize {
        (z * self.size[1] + y) * self.size[0] + x
    }

    fn corner(&self, p: IVec3) -> f32 {
        let [x, y, z] = p.to_array().map(|v| v as usize);
        if x >= self.size[0] || y >= self.size[1] || z >= self.size[2] {
            return AIR;
        }
        self.samples[self.index(x, y, z)]
    }
}

impl SdfField for SnowField {
    fn sample(&self, p: Vec3) -> f32 {
        let grid = p / self.pitch_m;
        let cell = grid.floor();
        let weight = grid - cell;
        let base = cell.as_ivec3();
        let along_x = |offset| {
            let a = self.corner(base + offset);
            let b = self.corner(base + offset + IVec3::X);
            a + weight.x * (b - a)
        };
        let along_y = |offset| {
            let a = along_x(offset);
            let b = along_x(offset + IVec3::Y);
            a + weight.y * (b - a)
        };
        let near = along_y(IVec3::ZERO);
        let far = along_y(IVec3::Z);
        near + weight.z * (far - near)
    }
}

/// Meshed cell centers lie at `cell * pitch_m` in the caller's material frame.
/// A halo of air closes the roof, fracture faces and underside even when the
/// component is only one voxel thick. The caller retains the indexed mesh
/// by component and applies its current rigid transform for rendering.
pub(super) fn surface(cells: &[[i32; 3]], pitch_m: f32, dirt: f32) -> Mesh {
    let Some(first) = cells.first().copied().map(IVec3::from_array) else {
        return Mesh::default();
    };
    if !pitch_m.is_finite() || pitch_m <= 0.0 {
        return Mesh::default();
    }
    let (low, high) = cells
        .iter()
        .copied()
        .map(IVec3::from_array)
        .fold((first, first), |(low, high), cell| {
            (low.min(cell), high.max(cell))
        });
    let low_coords = low.to_array();
    let high_coords = high.to_array();
    let span = std::array::from_fn::<_, 3, _>(|axis| {
        i64::from(high_coords[axis]) - i64::from(low_coords[axis])
    });
    if span.iter().any(|&axis| axis > 126) {
        return Mesh::default();
    }
    let size = span.map(|axis| axis as usize + 1);
    let sample_count = size.iter().product();
    if sample_count > MAX_SAMPLES {
        return Mesh::default();
    }
    let mut field = SnowField {
        size,
        pitch_m,
        samples: vec![AIR; sample_count],
    };
    for coords in cells {
        let cell = IVec3::from_array(*coords);
        let [x, y, z] = (cell - low).to_array().map(|v| v as usize);
        let index = field.index(x, y, z);
        // Small, material-fixed variations keep rounded fracture edges from
        // reading as a regular grid. Every packed sample remains solid.
        field.samples[index] = -0.5 + 0.14 * (grain(cell) - 0.5);
    }
    let mut shell = extract_surface_nets_shell(
        Vec3::splat(-pitch_m),
        size.map(|axis| axis + 1),
        pitch_m,
        &field,
    );
    let origin = low.as_vec3() * pitch_m;
    let dirt = if dirt.is_finite() {
        dirt.clamp(0.0, 1.0)
    } else {
        0.0
    };
    // The signed field carries the split and the underside. Relax the shared
    // vertices between cells so the original integer stair steps don't become
    // rows of square buttresses along an otherwise continuous fracture plane.
    relax_surface(&mut shell.positions, &shell.indices);
    let mut positions = shell.positions;
    for (p, normal) in positions.iter_mut().zip(shell.normals) {
        *p += origin;
        let warp = Vec3::new(
            (23.0 * p.x + 17.0 * p.z + 9.0 * p.y).sin(),
            (19.0 * p.z - 16.0 * p.x + 12.0 * p.y).sin(),
            (31.0 * p.x + 21.0 * p.y - 12.0 * p.z).sin(),
        );
        // Two scales of deformation break the grid silhouette. Work in the
        // material frame so neither a tumble nor a reopen slides the detail.
        let crust = ((p.y * 44.0 + p.x * 5.0 + p.z * 8.0).sin()
            + (p.y * 13.0 + p.z * 16.0).sin() * 0.6)
            * 0.055;
        *p += (warp * 0.10 + normal * crust) * pitch_m;
    }
    let mut normals = vec![Vec3::ZERO; positions.len()];
    for tri in shell.indices.chunks_exact(3) {
        let [i, j, k] = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
        let n = (positions[j] - positions[i]).cross(positions[k] - positions[i]);
        normals[i] += n;
        normals[j] += n;
        normals[k] += n;
    }
    let vertices = positions
        .into_iter()
        .zip(normals)
        .map(|(p, outward)| {
            let outward = outward.normalize_or(Vec3::Y);
            let upward = outward.y.max(0.0);
            let layering = p.y + (14.0 * p.x + 9.0 * p.z).sin() * 0.018;
            let band = 0.5 + 0.5 * (layering * 64.0).sin();
            let packing = 0.34 + 0.32 * (1.0 - upward) + 0.17 * band;
            let damp = 0.05 + 0.10 * (1.0 - upward) + 0.12 * band + 0.14 * dirt;
            Vertex::new(
                p,
                outward,
                [packing, damp, dirt * (0.18 + 0.72 * (1.0 - upward))],
                snow_impact::SURFACE,
            )
            .with_uv(17.5 * p.x + 7.2 * p.y, 17.5 * p.z + 9.3 * p.y)
        })
        .collect();
    Mesh {
        vertices,
        indices: shell.indices,
    }
}

fn relax_surface(positions: &mut [Vec3], indices: &[u32]) {
    let mut degrees = vec![0.0; positions.len()];
    for &index in indices {
        degrees[index as usize] += 2.0;
    }
    let mut sums = vec![Vec3::ZERO; positions.len()];
    // Taubin relax/reinflate keeps a thin plate from losing its entire
    // thickness while softening one-voxel corners along the break. The
    // closed mesh counts each edge twice in both the degree and sum.
    for factor in [0.56, -0.45] {
        sums.fill(Vec3::ZERO);
        for face in indices.chunks_exact(3) {
            let [i, j, k] = [face[0] as usize, face[1] as usize, face[2] as usize];
            sums[i] += positions[j] + positions[k];
            sums[j] += positions[i] + positions[k];
            sums[k] += positions[i] + positions[j];
        }
        for (p, (&sum, &degree)) in positions.iter_mut().zip(sums.iter().zip(&degrees)) {
            if degree > 0.0 {
                *p += (sum / degree - *p) * factor;
            }
        }
    }
}

fn grain(p: IVec3) -> f32 {
    let [x, y, z] = p.to_array().map(|v| v as u32);
    let mut bits =
        x.wrapping_mul(0x9e37_79b9) ^ y.wrapping_mul(0x85eb_ca6b) ^ z.wrapping_mul(0xc2b2_ae35);
    bits = (bits ^ (bits >> 16)).wrapping_mul(0x7feb_352d);
    ((bits ^ (bits >> 15)) >> 8) as f32 / 16_777_215.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    #[test]
    fn thin_detached_slab_has_closed_outward_fracture_faces() {
        let cells: Vec<_> = (-3..=3)
            .flat_map(|x| (2..=4).map(move |z| [x, 0, z]))
            .collect();
        let mesh = surface(&cells, 0.045, 0.27);
        mesh.validate().unwrap();
        let mut edges = BTreeMap::new();
        let mut signed_volume_l = 0.0;
        for triangle in mesh.indices.chunks_exact(3) {
            let [a, b, c] = [triangle[0], triangle[1], triangle[2]];
            for (i, j) in [(a, b), (b, c), (c, a)] {
                *edges.entry((i.min(j), i.max(j))).or_insert(0) += 1;
            }
            let [pa, pb, pc] =
                [a, b, c].map(|i| Vec3::from_array(mesh.vertices[i as usize].position));
            signed_volume_l += pa.dot(pb.cross(pc)) * (1000.0 / 6.0);
        }
        assert!(edges.values().all(|&count| count == 2));
        for axis in [Vec3::X, Vec3::Y, Vec3::Z] {
            assert!(
                mesh.vertices
                    .iter()
                    .any(|v| Vec3::from_array(v.normal).dot(axis) > 0.55)
            );
            assert!(
                mesh.vertices
                    .iter()
                    .any(|v| Vec3::from_array(v.normal).dot(axis) < -0.55)
            );
        }
        assert!(
            signed_volume_l > 1.1 && signed_volume_l < 2.3,
            "{signed_volume_l}"
        );

        let reversed = surface(&cells.into_iter().rev().collect::<Vec<_>>(), 0.045, 0.27);
        assert_eq!(mesh.indices, reversed.indices);
        assert_eq!(
            bytemuck::cast_slice::<_, u8>(&mesh.vertices),
            bytemuck::cast_slice::<_, u8>(&reversed.vertices),
        );
    }
}
