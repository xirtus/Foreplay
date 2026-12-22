// SPDX-License-Identifier: MPL-2.0

use super::{Mesh, river_x, terrain_height};
use bevy_math::{Vec2, Vec3, Vec3Swizzles};
use std::sync::Arc;

pub(super) const STATION_M: f32 = -15.0;
pub(super) const CHANNEL_OFFSET_M: f32 = 1.75;

/// The render, contact and Neptune obstacle data for the movable creek stone.
pub struct RiverBoulder {
    original: Arc<Mesh>,
    placed: Arc<Mesh>,
    bounds_xz: [Vec2; 2],
    position: Vec3,
}

impl RiverBoulder {
    pub const EDIT_OFFSET_XZ: Vec2 = Vec2::new(2.10, 0.0);

    pub fn original_xz() -> Vec2 {
        Vec2::new(river_x(STATION_M) + CHANNEL_OFFSET_M, STATION_M)
    }

    pub fn new(mesh: Mesh) -> Result<Self, String> {
        mesh.validate()?;
        let bounds_xz = mesh_bounds_xz(&mesh);
        let mesh = Arc::new(mesh);
        Ok(Self {
            original: Arc::clone(&mesh),
            placed: mesh,
            bounds_xz,
            position: Self::on_bed(Self::original_xz()),
        })
    }

    pub fn mesh(&self) -> &Mesh {
        &self.placed
    }

    /// The bed contact datum at the authored centre, in world metres.
    pub fn position(&self) -> Vec3 {
        self.position
    }

    pub fn bounds_xz(&self) -> [Vec2; 2] {
        self.bounds_xz
    }

    /// Place the original shape on the creek bed at an absolute coordinate.
    pub fn translated_to(&self, xz: Vec2) -> Result<Self, String> {
        let original_xz = Self::original_xz();
        if !xz.is_finite()
            || !(original_xz.x - 0.85..=original_xz.x + Self::EDIT_OFFSET_XZ.x).contains(&xz.x)
            || !(STATION_M - 0.8..=STATION_M + 0.8).contains(&xz.y)
        {
            return Err("Rainline boulder position is outside the editable creek reach".into());
        }
        let position = Self::on_bed(xz);
        let offset = position - Self::on_bed(original_xz);
        let placed = if offset == Vec3::ZERO {
            Arc::clone(&self.original)
        } else {
            Arc::new(Mesh {
                vertices: self
                    .original
                    .vertices
                    .iter()
                    .copied()
                    .map(|mut vertex| {
                        vertex.position = (Vec3::from_array(vertex.position) + offset).to_array();
                        vertex
                    })
                    .collect(),
                indices: self.original.indices.clone(),
            })
        };
        Ok(Self {
            original: Arc::clone(&self.original),
            bounds_xz: mesh_bounds_xz(&placed),
            placed,
            position,
        })
    }

    fn on_bed(xz: Vec2) -> Vec3 {
        Vec3::new(xz.x, terrain_height(xz.x, xz.y), xz.y)
    }

    /// Highest upward-facing render triangle below the query point.
    pub fn support_below(&self, point: Vec3) -> Option<(f32, Vec3)> {
        let xz = point.xz();
        let [low, high] = self.bounds_xz;
        if !point.is_finite() || !xz.cmpge(low).all() || !xz.cmple(high).all() {
            return None;
        }
        let mesh = self.mesh();
        let mut support: Option<(f32, Vec3)> = None;
        for triangle in mesh.indices.chunks_exact(3) {
            let [a, b, c] = [triangle[0], triangle[1], triangle[2]]
                .map(|i| Vec3::from_array(mesh.vertices[i as usize].position));
            let ab = b - a;
            let ac = c - a;
            let normal = ab.cross(ac);
            if normal.y <= 1.0e-8 {
                continue;
            }
            let relative = xz - a.xz();
            let u = relative.perp_dot(ac.xz()) / -normal.y;
            let v = ab.xz().perp_dot(relative) / -normal.y;
            if u >= -1.0e-5 && v >= -1.0e-5 && u + v <= 1.0 + 1.0e-5 {
                let height = a.y + u * ab.y + v * ac.y;
                if height <= point.y && support.is_none_or(|(previous, _)| height > previous) {
                    support = Some((height, normal.normalize()));
                }
            }
        }
        support
    }
}

fn mesh_bounds_xz(mesh: &Mesh) -> [Vec2; 2] {
    mesh.vertices.iter().fold(
        [Vec2::splat(f32::INFINITY), Vec2::splat(f32::NEG_INFINITY)],
        |[low, high], vertex| {
            let point = Vec3::from_array(vertex.position).xz();
            [low.min(point), high.max(point)]
        },
    )
}

#[cfg(test)]
mod tests {
    use super::super::river_obstacles;
    use super::*;

    #[test]
    fn boulder_queries_the_translated_render_surface_and_restores_exact_vertices() {
        let [mesh, _] = river_obstacles().unwrap();
        let original = RiverBoulder::new(mesh).unwrap();
        let start = RiverBoulder::original_xz();
        let moved = original
            .translated_to(start + RiverBoulder::EDIT_OFFSET_XZ)
            .unwrap();
        let probe = original.position() + Vec3::Y * 4.0;
        let (height, normal) = original.support_below(probe).unwrap();
        let shift = moved.position() - original.position();
        let (moved_height, moved_normal) = moved.support_below(probe + shift).unwrap();
        assert!((moved_height - height - shift.y).abs() < 1.0e-5);
        assert!(moved_normal.dot(normal) > 0.999);
        assert!(moved.support_below(probe).is_none());
        assert!(original.support_below(probe.with_y(height - 2.0)).is_none());
        assert!(moved.translated_to(start + Vec2::X * 8.0).is_err());
        assert!(moved.translated_to(Vec2::splat(f32::NAN)).is_err());

        let restored = moved.translated_to(start).unwrap();
        assert!(Arc::ptr_eq(&restored.placed, &original.placed));
        assert_eq!(restored.bounds_xz(), original.bounds_xz());
    }
}
