// SPDX-License-Identifier: MPL-2.0
//! Deterministic indexed pages for static Boughward geometry.

use std::{
    collections::{BTreeMap, HashMap},
    ops::Range,
};

use bevy_math::Vec3;
use foreplay_render::pipeline::Frustum;

use super::Vertex;

#[derive(Clone, Debug)]
struct Page {
    min: Vec3,
    max: Vec3,
    indices: Range<u32>,
}

#[derive(Debug)]
pub(super) struct CookedMesh {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
    pages: Vec<Page>,
}

impl CookedMesh {
    pub(super) fn cook(source: &[Vertex]) -> Self {
        let mut tiles = BTreeMap::<[i32; 3], Vec<usize>>::new();
        for (i, triangle) in source.chunks_exact(3).enumerate() {
            let [a, b, c] =
                [triangle[0], triangle[1], triangle[2]].map(|v| Vec3::from_array(v.position));
            let cell = (a + b + c) / (3.0 * 28.0);
            tiles
                .entry(cell.floor().as_ivec3().to_array())
                .or_default()
                .push(i * 3);
        }
        let mut cooked = Self {
            vertices: Vec::new(),
            indices: Vec::with_capacity(source.len()),
            pages: Vec::with_capacity(tiles.len()),
        };
        let mut known = HashMap::<[u32; 10], u32>::new();
        for starts in tiles.values() {
            let start = cooked.indices.len() as u32;
            let mut min = Vec3::splat(f32::INFINITY);
            let mut max = Vec3::splat(f32::NEG_INFINITY);
            for &offset in starts {
                for &vertex in &source[offset..offset + 3] {
                    let position = Vec3::from_array(vertex.position);
                    min = min.min(position);
                    max = max.max(position);
                    let key = bytemuck::cast::<Vertex, [u32; 10]>(vertex);
                    let index = *known.entry(key).or_insert_with(|| {
                        let index = cooked.vertices.len() as u32;
                        cooked.vertices.push(vertex);
                        index
                    });
                    cooked.indices.push(index);
                }
            }
            cooked.pages.push(Page {
                min,
                max,
                indices: start..cooked.indices.len() as u32,
            });
        }
        cooked
    }

    pub(super) fn bytes(&self) -> usize {
        std::mem::size_of_val(self.vertices.as_slice())
            + std::mem::size_of_val(self.indices.as_slice())
    }

    pub(super) fn visibility(&self) -> Visibility {
        Visibility {
            pages: self.pages.clone(),
            ranges: Vec::with_capacity(self.pages.len()),
        }
    }
}

pub(super) struct Visibility {
    pages: Vec<Page>,
    ranges: Vec<Range<u32>>,
}

impl Visibility {
    pub(super) fn visible(&mut self, frustum: &Frustum) -> &[Range<u32>] {
        self.ranges.clear();
        for page in &self.pages {
            if frustum.intersects_aabb(page.min, page.max) {
                if let Some(last) = self.ranges.last_mut()
                    && last.end == page.indices.start
                {
                    last.end = page.indices.end;
                } else {
                    self.ranges.push(page.indices.clone());
                }
            }
        }
        &self.ranges
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_math::Mat4;

    fn stone(x: f32, y: f32) -> Vertex {
        Vertex {
            position: [x, y, 0.5],
            normal: [0.0, 0.0, 1.0],
            color: [0.2; 3],
            material: 0,
        }
    }

    #[test]
    fn exact_index_welding_keeps_triangles_and_culls_hidden_tiles() {
        let a = stone(0.0, 0.0);
        let b = stone(0.4, 0.0);
        let c = stone(0.0, 0.4);
        let far = [stone(48.0, 0.0), stone(48.4, 0.0), stone(48.0, 0.4)];
        let source = [a, b, c, a, b, c, far[0], far[1], far[2]];
        let mesh = CookedMesh::cook(&source);
        assert_eq!(mesh.vertices.len(), 6);
        assert_eq!(mesh.indices, [0, 1, 2, 0, 1, 2, 3, 4, 5]);
        assert_eq!(
            mesh.visibility()
                .visible(&Frustum::from_view_projection(&Mat4::IDENTITY)),
            &[0..6]
        );
    }
}
