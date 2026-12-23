// SPDX-License-Identifier: MPL-2.0
//! Polyamour picking on the authored terrain grid.

use bevy_math::{Vec2, Vec3};
use foreplay_ir::road::RoadTerrain;

use crate::selection_raycast::{Ray3D, ray_triangle_intersect};

/// Visit intersected cells in ray order and test the two native support triangles.
/// The caller supplies a validated terrain tile.
pub fn pick_terrain(ray: Ray3D, terrain: &RoadTerrain, near_m: f32) -> Option<Vec3> {
    if terrain.width < 2
        || terrain.height < 2
        || !ray.origin.is_finite()
        || !ray.direction.is_finite()
        || ray.direction == Vec3::ZERO
    {
        return None;
    }

    let origin = Vec2::from_array(terrain.origin_xz_m);
    let pitch = terrain.cell_size_m;
    let cells = [(terrain.width - 1) as i32, (terrain.height - 1) as i32];
    let point = (Vec2::new(ray.origin.x, ray.origin.z) - origin) / pitch;
    let travel = Vec2::new(ray.direction.x, ray.direction.z) / pitch;
    let mut enter = near_m;
    let mut exit = f32::INFINITY;
    for axis in 0..2 {
        let max = cells[axis] as f32;
        if travel[axis] == 0.0 {
            if !(0.0..=max).contains(&point[axis]) {
                return None;
            }
        } else {
            let a = -point[axis] / travel[axis];
            let b = (max - point[axis]) / travel[axis];
            enter = enter.max(a.min(b));
            exit = exit.min(a.max(b));
        }
    }
    if enter > exit || !enter.is_finite() {
        return None;
    }
    let at_entry = point + enter * travel;
    let mut cell = [
        (at_entry.x.floor() as i32).clamp(0, cells[0] - 1),
        (at_entry.y.floor() as i32).clamp(0, cells[1] - 1),
    ];
    let step = travel.to_array().map(|v| if v > 0.0 { 1 } else { -1 });
    let crossing = |axis: usize, cell: i32| {
        if travel[axis] == 0.0 {
            f32::INFINITY
        } else {
            let boundary = cell + i32::from(step[axis] > 0);
            (boundary as f32 - point[axis]) / travel[axis]
        }
    };
    let vertex = |x: i32, z: i32| {
        let i = z as usize * terrain.width as usize + x as usize;
        Vec3::new(
            origin.x + x as f32 * pitch,
            terrain.heights_m[i],
            origin.y + z as f32 * pitch,
        )
    };

    while (0..2).all(|axis| (0..cells[axis]).contains(&cell[axis])) {
        let [x, z] = cell;
        let [top, right, down, far] = [
            vertex(x, z),
            vertex(x + 1, z),
            vertex(x, z + 1),
            vertex(x + 1, z + 1),
        ];
        let mut hits = [
            ray_triangle_intersect(ray, top, down, right),
            ray_triangle_intersect(ray, right, down, far),
        ]
        .into_iter()
        .flatten()
        .filter(|&t| t >= near_m);
        if let Some(first) = hits.next() {
            return Some(ray.at(hits.fold(first, f32::min)));
        }
        let next = [crossing(0, x), crossing(1, z)];
        let at = next[0].min(next[1]);
        if !at.is_finite() || at > exit {
            return None;
        }
        for axis in 0..2 {
            if next[axis] == at {
                cell[axis] += step[axis];
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn terrain_pick_hits_native_triangle_along_vertical_and_diagonal_rays() {
        let terrain = RoadTerrain {
            width: 2,
            height: 2,
            origin_xz_m: [10.0, 20.0],
            cell_size_m: 1.0,
            heights_m: vec![0.0, 1.0, 1.0, 0.0],
        };
        let ray = Ray3D {
            origin: Vec3::new(10.25, 2.0, 20.25),
            direction: -Vec3::Y,
        };
        assert_eq!(
            pick_terrain(ray, &terrain, 0.01),
            Some(Vec3::new(10.25, 0.5, 20.25))
        );
        let ray = Ray3D {
            origin: Vec3::new(9.25, 1.5, 19.25),
            direction: Vec3::new(1.0, -1.0, 1.0),
        };
        assert_eq!(
            pick_terrain(ray, &terrain, 0.01),
            Some(Vec3::new(10.25, 0.5, 20.25))
        );
        let miss = Ray3D {
            origin: ray.origin,
            direction: -ray.direction,
        };
        assert!(pick_terrain(miss, &terrain, 0.01).is_none());
    }
}
