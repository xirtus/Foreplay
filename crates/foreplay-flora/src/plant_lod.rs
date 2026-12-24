// SPDX-License-Identifier: MPL-2.0
//! Area-weighted Gaussian proxy baking for indexed understory surfaces.

use crate::splat::RelightableFloraSplat48;
use bevy_math::{IVec3, Mat3, Quat, Vec3};
use bytemuck::{Pod, Zeroable};
use std::collections::BTreeMap;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct PlantSurfaceVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub color: [f32; 3],
    pub transmission: f32,
}

struct SurfaceMoment {
    area: f32,
    first: Vec3,
    second: Mat3,
    normal: Vec3,
    color: Vec3,
    transmission: f32,
}

impl Default for SurfaceMoment {
    fn default() -> Self {
        Self {
            area: 0.0,
            first: Vec3::ZERO,
            second: Mat3::ZERO,
            normal: Vec3::ZERO,
            color: Vec3::ZERO,
            transmission: 0.0,
        }
    }
}

fn outer(v: Vec3) -> Mat3 {
    Mat3::from_cols(v * v.x, v * v.y, v * v.z)
}

fn major_axis(covariance: Mat3, reject: Vec3) -> Vec3 {
    let project = |v: Vec3| v - reject * v.dot(reject);
    let mut axis = [Vec3::X, Vec3::Y, Vec3::Z]
        .into_iter()
        .map(|v| project(covariance * project(v)))
        .max_by(|a, b| a.length_squared().total_cmp(&b.length_squared()))
        .unwrap_or(Vec3::ZERO)
        .normalize_or(if reject == Vec3::ZERO {
            Vec3::X
        } else {
            reject.any_orthonormal_vector()
        });
    for _ in 0..10 {
        axis = project(covariance * axis).normalize_or(axis);
    }
    axis
}

/// Fit one relightable proxy per occupied spatial cell. Triangles are grouped
/// by centroid, with exact uniform-triangle first and second moments. Use a
/// coarse geometric LOD as input, preserving area along leaves and petal rims.
#[must_use]
pub fn bake_plant_splats(
    vertices: &[PlantSurfaceVertex],
    indices: &[u32],
    cell_m: f32,
    species_id: u8,
) -> Vec<RelightableFloraSplat48> {
    if !cell_m.is_finite() || cell_m <= 0.0 {
        return Vec::new();
    }
    let mut cells = BTreeMap::<(i32, i32, i32), SurfaceMoment>::new();
    for tri in indices.chunks_exact(3) {
        let (Some(a), Some(b), Some(c)) = (
            vertices.get(tri[0] as usize),
            vertices.get(tri[1] as usize),
            vertices.get(tri[2] as usize),
        ) else {
            continue;
        };
        let points = [a, b, c].map(|v| Vec3::from(v.position));
        let [p, q, r] = points;
        let area = (q - p).cross(r - p).length() * 0.5;
        if !area.is_finite() || area <= 1e-12 {
            continue;
        }
        let centroid = (p + q + r) / 3.0;
        let index = (centroid / cell_m).floor().as_ivec3();
        let origin = index.as_vec3() * cell_m;
        let [p, q, r] = points.map(|v| v - origin);
        let sum = p + q + r;
        let moment = cells.entry(index.into()).or_default();
        moment.area += area;
        moment.first += sum * (area / 3.0);
        moment.second += (outer(p) + outer(q) + outer(r) + outer(sum)) * (area / 12.0);
        moment.normal +=
            (Vec3::from(a.normal) + Vec3::from(b.normal) + Vec3::from(c.normal)) * (area / 3.0);
        moment.color +=
            (Vec3::from(a.color) + Vec3::from(b.color) + Vec3::from(c.color)) * (area / 3.0);
        moment.transmission += (a.transmission + b.transmission + c.transmission) * (area / 3.0);
    }
    cells
        .into_iter()
        .enumerate()
        .map(|(id, (cell, moment))| {
            let local_center = moment.first / moment.area;
            let covariance = moment.second * (1.0 / moment.area) - outer(local_center);
            let x = major_axis(covariance, Vec3::ZERO);
            let y = major_axis(covariance, x);
            let z = x.cross(y).normalize_or(x.any_orthonormal_vector());
            let y = z.cross(x);
            let sigma = |v: Vec3| v.dot(covariance * v).max(1e-6).sqrt();
            let scale = Vec3::new(sigma(x), sigma(y), sigma(z));
            let footprint = std::f32::consts::TAU * scale.x * scale.y;
            let opacity = 1.0 - (-moment.area / footprint).exp();
            let mean_normal = moment.normal.normalize_or(z);
            RelightableFloraSplat48::new(
                IVec3::from(cell).as_vec3() * cell_m + local_center,
                Quat::from_mat3(&Mat3::from_cols(x, y, z)),
                scale,
                opacity,
                (moment.color / moment.area).to_array(),
                mean_normal,
                [0.58, moment.transmission / moment.area, 1.0 - opacity, 0.95],
                id as u32,
                [0.0; 3],
                species_id,
                2,
                0,
                crate::rng::hash2(cell.0, cell.2, cell.1 as u32),
            )
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn planar_surface_bakes_a_thin_centered_repeatable_splat() {
        let vertices = [
            [0.001, 0.010, 0.001],
            [0.090, 0.010, 0.001],
            [0.001, 0.010, 0.055],
        ]
        .map(|position| PlantSurfaceVertex {
            position,
            normal: Vec3::Y.to_array(),
            color: [0.13, 0.39, 0.04],
            transmission: 0.46,
        });
        let fit = |i| bake_plant_splats(&vertices, i, 0.10, 22);
        let splats = fit(&[0, 1, 2]);
        assert_eq!(splats, fit(&[0, 1, 2]));
        assert_eq!(splats.len(), 1);
        let s = splats[0];
        let (scale, opacity) = s.scale_and_opacity();
        assert!(
            scale.x > scale.y && scale.y > scale.z && opacity > 0.3,
            "{scale:?}, {opacity}"
        );
        assert!(s.position().distance(Vec3::new(0.0306667, 0.010, 0.019)) < 1e-6);
        assert!(s.normal().dot(Vec3::Y) > 0.99);
        assert!(fit(&[0, 0, 0, 1, 2, 8]).is_empty());
    }
}
