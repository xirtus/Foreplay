// SPDX-License-Identifier: MPL-2.0

use std::collections::BTreeSet;

use bevy_math::Vec3;
use foreplay_render::HardwareDrawItem3D;

const UNCHANGED: u32 = u32::MAX;

#[derive(Debug)]
struct Triangle {
    vertices: [u32; 3],
    normal_slots: [u32; 3],
}

/// The complete triangle neighborhoods required to repair the affected normals.
#[derive(Debug, Default)]
pub(super) struct RegionalNormals {
    vertices: Vec<u32>,
    triangles: Vec<Triangle>,
}

impl RegionalNormals {
    pub(super) fn new(indices: &[u32], displaced: &BTreeSet<u32>) -> Self {
        if displaced.is_empty() {
            return Self::default();
        }
        let affected: BTreeSet<_> = indices
            .chunks_exact(3)
            .filter(|triangle| triangle.iter().any(|vertex| displaced.contains(vertex)))
            .flatten()
            .copied()
            .collect();
        let vertices: Vec<_> = affected.into_iter().collect();
        let triangles = indices
            .chunks_exact(3)
            .filter_map(|triangle| {
                let vertices_in_triangle = [triangle[0], triangle[1], triangle[2]];
                let normal_slots = vertices_in_triangle.map(|vertex| {
                    vertices
                        .binary_search(&vertex)
                        .map_or(UNCHANGED, |slot| slot as u32)
                });
                normal_slots
                    .iter()
                    .any(|&slot| slot != UNCHANGED)
                    .then_some(Triangle {
                        vertices: vertices_in_triangle,
                        normal_slots,
                    })
            })
            .collect();
        Self {
            vertices,
            triangles,
        }
    }

    pub(super) fn recompute(&self, item: &mut HardwareDrawItem3D) {
        let mut normals = vec![Vec3::ZERO; self.vertices.len()];
        // Preserve input triangle order so shared vertices accumulate the same
        // area-weighted contributions as a whole-mesh rebuild.
        for triangle in &self.triangles {
            let [a, b, c] = triangle
                .vertices
                .map(|vertex| Vec3::from_array(item.vertices[vertex as usize].position));
            let normal = (b - a).cross(c - a);
            for slot in triangle.normal_slots {
                if slot != UNCHANGED {
                    normals[slot as usize] += normal;
                }
            }
        }
        for (&vertex, normal) in self.vertices.iter().zip(normals) {
            item.vertices[vertex as usize].normal = normal.normalize_or(Vec3::Z).to_array();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_math::Mat4;
    use foreplay_render::HardwareVertex3D;

    #[test]
    fn regional_normals_match_full_neighborhood_without_overwriting_authored_normals() {
        let points = [
            Vec3::Z,
            Vec3::X,
            Vec3::Y,
            Vec3::ONE,
            Vec3::ZERO,
            Vec3::X,
            Vec3::Y,
        ];
        let authored_normal = [0.6, 0.8, 0.0];
        let mut item = HardwareDrawItem3D::new_cube(1.0, Mat4::IDENTITY, [1.0; 4], 0.5, 0.0);
        item.vertices = points
            .iter()
            .map(|point| HardwareVertex3D {
                position: point.to_array(),
                normal: authored_normal,
                ..Default::default()
            })
            .collect();
        item.indices = vec![0, 1, 2, 1, 3, 2, 4, 5, 6, 4, 4, 4];
        let regional = RegionalNormals::new(&item.indices, &BTreeSet::from([0, 4]));
        regional.recompute(&mut item);
        let expected = foreplay_persona::face_library::mesh_normals(&points, &item.indices);
        for (index, vertex) in item.vertices.iter().enumerate() {
            if index == 3 {
                assert_eq!(vertex.normal, authored_normal);
            } else {
                assert_eq!(vertex.normal, expected[index].to_array());
            }
        }
    }
}
