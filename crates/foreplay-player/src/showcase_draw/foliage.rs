// SPDX-License-Identifier: MPL-2.0
//! The two passes cull independently. All three vertices determine each
//! tile's conservative extent, including the wind envelope. No GPU repacks
//! on camera movement. The original collision positions stay unchanged.
use super::Vertex;
use bevy_math::{Mat4, Vec3};
use std::ops::Range;

/// Only the living ground receives continuous normals. Preserve the edges
/// of curbs, cliffs and masonry. Accumulate area-weighted face normals in
/// stable emission order; shared corners have bit-identical positions.
pub(crate) fn soften_earth(vertices: &mut [Vertex]) {
    let mut sums = std::collections::HashMap::new();
    let key = |v: &Vertex| v.position.map(f32::to_bits);
    for tri in vertices.chunks_exact(3).filter(|v| v[0].color >> 24 == 11) {
        let [a, b, c] = [0, 1, 2].map(|i| Vec3::from(tri[i].position));
        let facet = (b - a).cross(c - a);
        for p in tri {
            *sums.entry(key(p)).or_insert(Vec3::ZERO) += facet;
        }
    }
    for p in vertices.iter_mut().filter(|v| v.color >> 24 == 11) {
        if let Some(n) = sums[&key(p)].try_normalize() {
            p.normal = n.extend(0.).to_array().map(|a| (a * 127.).round() as i8);
        }
    }
}

struct Tile {
    center: Vec3,
    half: Vec3,
    end: u32,
}
pub(crate) struct Tiles(Vec<Tile>);
impl Tiles {
    pub(crate) fn pack(points: &mut [Vertex], pitch: f32) -> Self {
        let triangles: &mut [[Vertex; 3]] = bytemuck::cast_slice_mut(points);
        let key = |tri: &[Vertex; 3]| {
            let sum = tri
                .iter()
                .fold(Vec3::ZERO, |s, v| s + Vec3::from(v.position));
            let cell = (sum / (pitch * 3.)).floor();
            (cell.z as i32, cell.x as i32)
        };
        // Stable within a cell, keeping the terrain before the dense plants.
        triangles.sort_by_cached_key(key);
        let mut tiles = Vec::new();
        let mut end = 0;
        for chunk in triangles.chunk_by(|a, b| key(a) == key(b)) {
            let (mut min, mut max) = (Vec3::INFINITY, Vec3::NEG_INFINITY);
            for p in chunk.iter().flatten() {
                let v = Vec3::from(p.position);
                min = min.min(v);
                max = max.max(v);
            }
            end += (3 * chunk.len()) as u32;
            tiles.push(Tile {
                center: (max + min) * 0.5,
                half: (max - min) * 0.5 + Vec3::splat(0.16),
                end,
            });
        }
        Self(tiles)
    }
    pub(crate) fn ranges(&self, clip: [[f32; 4]; 4], mut draw: impl FnMut(Range<u32>)) {
        let m = Mat4::from_cols_array_2d(&clip);
        let [x, y, z, w] = [0, 1, 2, 3].map(|i| m.row(i));
        let planes = [w + x, w - x, w + y, w - y, z, w - z].map(|p| (p, p.truncate().abs()));
        let mut start = 0;
        let mut last = 0;
        for tile in &self.0 {
            if planes
                .iter()
                .any(|(p, extent)| p.dot(tile.center.extend(1.)) + extent.dot(tile.half) < 0.)
            {
                if start != last {
                    draw(start..last)
                }
                start = tile.end;
            }
            last = tile.end;
        }
        if start != last {
            draw(start..last)
        }
    }
}

#[test]
fn independent_camera_and_light_visibility() {
    let mut v = Vec::new();
    for x in [-6., 0., 6., 12.] {
        let p = Vec3::new(x, 0., 0.5);
        Vertex::face(
            &mut v,
            [p, p + Vec3::X * 0.3, p + Vec3::Y * 0.3],
            0x0b344832,
        )
    }
    // One long branch overhangs the previous tile by several metres.
    Vertex::face(
        &mut v,
        [
            Vec3::new(1.08, 0., 0.5),
            Vec3::new(5., 0., 0.5),
            Vec3::new(6., 1., 0.5),
        ],
        0x10731812,
    );
    let tiles = Tiles::pack(&mut v, 2.);
    let ranges = |offset: f32| {
        let mut drawn = Vec::new();
        tiles.ranges(
            Mat4::from_translation(Vec3::X * offset).to_cols_array_2d(),
            |r| drawn.extend(r),
        );
        drawn
    };
    assert_eq!(ranges(0.), (3..9).collect::<Vec<_>>());
    assert_eq!(ranges(-12.), vec![12, 13, 14]);
    assert!(ranges(-24.).is_empty());
}

#[test]
fn turf_normals_join_edges_without_moving_geometry() {
    let mut v = Vec::new();
    let grass = 0x0b6a8040;
    let a = Vec3::ZERO;
    let b = Vec3::Z;
    Vertex::face(&mut v, [a, b, Vec3::X], grass);
    Vertex::face(&mut v, [b, a, Vec3::Y * 0.5 - Vec3::X], grass);
    Vertex::face(&mut v, [a, Vec3::X, b], 0x03333020);
    let original = v.clone();
    soften_earth(&mut v);
    assert_ne!(original[0].normal, v[0].normal);
    assert_eq!(v[0].normal, v[4].normal);
    assert_eq!(v[6].normal, original[6].normal);
    assert!(
        v.iter()
            .zip(&original)
            .all(|(a, b)| a.position == b.position && a.color == b.color)
    );
}
