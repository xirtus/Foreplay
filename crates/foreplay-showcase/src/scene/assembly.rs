// SPDX-License-Identifier: GPL-3.0-only
//! Ordered assembly of already placed geometry. Keep a list until every size is known, then
//! grow the first district only once and release each source as soon as it has been consumed.

use crate::mesh::{Content, InstancedSet, Mesh};
use bevy_math::{Mat4, Vec3};
use std::borrow::Cow;

#[derive(Default)]
pub(super) struct Assembly<'a> {
    opaque: Vec<Cow<'a, Mesh>>,
    glass: Vec<Cow<'a, Mesh>>,
    pub(super) instanced: Vec<InstancedSet>,
}

impl<'a> Assembly<'a> {
    pub(super) fn push(&mut self, c: Content) {
        self.solid(c.opaque);
        self.glass.push(Cow::Owned(c.glass));
        self.instanced.extend(c.instanced);
    }

    pub(super) fn solid(&mut self, mesh: Mesh) {
        self.opaque.push(Cow::Owned(mesh));
    }

    pub(super) fn cascade(&mut self, mesh: &'a Mesh) {
        // The layout also keeps this mesh for the waterfall.
        self.opaque.push(Cow::Borrowed(mesh));
    }

    pub(super) fn finish(self) -> Content {
        Content {
            opaque: merge(self.opaque),
            glass: merge(self.glass),
            instanced: self.instanced,
        }
    }
}

fn merge(parts: Vec<Cow<'_, Mesh>>) -> Mesh {
    let nv: usize = parts.iter().map(|m| m.vertices.len()).sum();
    let ni: usize = parts.iter().map(|m| m.indices.len()).sum();
    let mut parts = parts.into_iter();
    let Some(first) = parts.next() else {
        return Mesh::new();
    };
    let mut out = first.into_owned();
    out.vertices.reserve_exact(nv - out.vertices.len());
    out.indices.reserve_exact(ni - out.indices.len());
    for part in parts {
        let base = out.vertices.len() as u32;
        out.vertices.extend_from_slice(&part.vertices);
        out.indices.extend(part.indices.iter().map(|i| i + base));
    }
    // Match Mesh::append(IDENTITY), including signed zero and normals that need normalization.
    // The shared frame workers have a serial fallback and work on disjoint vertex ranges.
    let xf = Mat4::IDENTITY;
    let nm = xf.inverse().transpose();
    crate::workers::fill(&mut out.vertices, |_, v| {
        v.pos = xf.transform_point3(Vec3::from(v.pos)).to_array();
        v.normal = nm
            .transform_vector3(Vec3::from(v.normal))
            .normalize_or_zero()
            .to_array();
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::Vertex;

    #[test]
    fn placed_geometry_matches_sequential_append_byte_for_byte() {
        let part = |count: u32| Mesh {
            vertices: (0..count)
                .map(|i| Vertex {
                    pos: [i as f32, -0.0, -0.12],
                    normal: match i % 3 {
                        0 => [-0.0, 0.0, 0.0],
                        1 => [1.0, -0.125, 2.0],
                        _ => [0.001, 0.7, -0.35],
                    },
                    mat: 12,
                    aux: -0.7,
                    ao: 0.67,
                    ..Vertex::default()
                })
                .collect(),
            indices: (0..count).rev().collect(),
        };
        let cascade = part(39);
        let mut old = Content::default();
        let mut assembly = Assembly::default();
        for count in [0, 2049, 3, 8193] {
            let data = Content {
                opaque: part(count),
                glass: part(3),
                instanced: vec![InstancedSet {
                    name: count.to_string(),
                    ..Default::default()
                }],
            };
            old.opaque.append(&data.opaque, Mat4::IDENTITY);
            old.glass.append(&data.glass, Mat4::IDENTITY);
            assembly.push(data);
        }
        old.opaque.append(&cascade, Mat4::IDENTITY);
        assembly.cascade(&cascade);
        let new = assembly.finish();
        for (a, b) in [(&old.opaque, &new.opaque), (&old.glass, &new.glass)] {
            assert_eq!(a.indices, b.indices);
            assert_eq!(
                bytemuck::cast_slice::<_, u8>(&a.vertices),
                bytemuck::cast_slice::<_, u8>(&b.vertices)
            );
        }
        assert_eq!(
            new.instanced
                .iter()
                .map(|s| s.name.as_str())
                .collect::<Vec<_>>(),
            ["0", "2049", "3", "8193"]
        );
    }
}
