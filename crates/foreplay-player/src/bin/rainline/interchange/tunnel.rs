// SPDX-License-Identifier: MPL-2.0
//! A bound RockForge passage through the north ridge over Causeway pavement.

use std::fmt;

use bevy_math::{Vec2, Vec3, Vec3Swizzles};
use foreplay_ir::rock_recipe::{RockFormation, RockOutput, RockPassageSpec, RockRecipe};
use foreplay_terrain::{roads::authored::RoadPatchMesh, rockforge::carve_bound_terrain_surface};

use crate::rainline::interchange_replay::TUNNEL_EXIT_Z_M;

use super::{
    CookedInterchange, Mesh, SupportId, Terrain, VALLEY_COLUMNS, VALLEY_ROWS, Vertex, noise, smooth,
};

const SOUTH: f32 = 154.0;
const NORTH: f32 = 198.0;
const CHECK_Z: f32 = 180.0;
const HALF_WIDTH: f32 = 6.45;
const HEADROOM: f32 = 5.35;
const CAMERA: Vec3 = Vec3::new(2.8, 2.7, 175.0);

pub(super) fn host_height(p: Vec2, original: f32) -> f32 {
    let blend = (1.0 - smooth(7.5, 29.0, p.x.abs()))
        * smooth(138.0, 151.0, p.y)
        * (1.0 - smooth(201.0, 220.0, p.y));
    let rise = smooth(155.0, 171.0, p.y) * (1.0 - smooth(185.0, 198.0, p.y));
    let strata = noise(p * Vec2::new(0.19, 0.26)) - 0.5;
    let grade = -0.14 + rise * (9.15 + strata * 1.4 + 0.6 * (p.x * 0.33).sin());
    original + blend * (grade - original)
}

pub(super) struct TunnelReceipt {
    triangles: usize,
    min_headroom: f32,
    min_wall_distance: f32,
    camera_roof_clearance: f32,
}

impl fmt::Display for TunnelReceipt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "RockForge_tunnel=bound Gneiss through-bore")?;
        writeln!(f, "RockForge_tunnel_triangles={}", self.triangles)?;
        writeln!(
            f,
            "RockForge_tunnel_open_portal_checks_z_m={SOUTH:.1},{NORTH:.1}"
        )?;
        writeln!(
            f,
            "RockForge_tunnel_open_exit_drive_gate_z_m={TUNNEL_EXIT_Z_M:.1}"
        )?;
        writeln!(
            f,
            "RockForge_tunnel_min_headroom_m={:.3}",
            self.min_headroom
        )?;
        writeln!(
            f,
            "RockForge_tunnel_min_wall_distance_m={:.3}",
            self.min_wall_distance
        )?;
        writeln!(
            f,
            "RockForge_tunnel_camera_roof_clearance_m={:.3}",
            self.camera_roof_clearance
        )
    }
}

pub(super) fn carve(
    terrain: &Terrain,
    road: &CookedInterchange,
    solid: &mut Mesh,
) -> Result<TunnelReceipt, String> {
    let (x0, z0) = Terrain::cell(Vec2::new(-14.0, 140.0));
    let (x1, z1) = Terrain::cell(Vec2::new(14.0, 212.0));
    let width = x1 - x0 + 1;
    let cell_columns = VALLEY_COLUMNS - 1;
    if solid.indices.len() != cell_columns * (VALLEY_ROWS - 1) * 6 {
        return Err("RockForge tunnel requires the unmodified Rainline terrain mesh".into());
    }
    let patch = RoadPatchMesh {
        positions_m: (z0..=z1)
            .flat_map(|z| {
                (x0..=x1).map(move |x| {
                    let p = Terrain::point(x, z);
                    [p.x, terrain.height[z * VALLEY_COLUMNS + x], p.y]
                })
            })
            .collect(),
        triangle_indices: (0..z1 - z0)
            .flat_map(|z| {
                (0..x1 - x0).flat_map(move |x| {
                    let a = (z * width + x) as u32;
                    let b = a + 1;
                    let c = a + width as u32;
                    let d = c + 1;
                    [a, c, b, b, c, d]
                })
            })
            .collect(),
    };
    let floor_south = road_height(road, Vec2::new(0.0, SOUTH))?;
    let floor_north = road_height(road, Vec2::new(0.0, NORTH))?;
    let mut recipe = RockRecipe::preset(RockFormation::Gneiss, 15.0, 10.0, 42_059);
    recipe.output = RockOutput::Tunnel;
    recipe.passages = vec![RockPassageSpec {
        waypoints_m: vec![[0.0, floor_south, 149.0], [0.0, floor_north, 202.0]],
        half_width_m: HALF_WIDTH,
        headroom_m: HEADROOM,
        vault_rise_m: 0.75,
        flat_floor_allowance_m: 0.32,
    }];
    let carved = carve_bound_terrain_surface(&patch, &[recipe], |p| {
        p.x.abs() < HALF_WIDTH + 0.35 && (142.0..209.0).contains(&p.y)
    })?;
    let receipt = verify(road, &carved)?;
    let mut old_cells = std::mem::take(&mut solid.indices);
    let mut cell = 0;
    old_cells.retain(|_| {
        let x = (cell / 6) % cell_columns;
        let z = (cell / 6) / cell_columns;
        cell += 1;
        !(x0..x1).contains(&x) || !(z0..z1).contains(&z)
    });
    solid.indices = old_cells;
    append_patch(solid, &carved, terrain);
    Ok(receipt)
}

fn append_patch(mesh: &mut Mesh, patch: &RoadPatchMesh, terrain: &Terrain) {
    let base = mesh.vertices.len() as u32;
    let mut normals = vec![Vec3::ZERO; patch.positions_m.len()];
    for face in patch.triangle_indices.chunks_exact(3) {
        let [a, b, c] =
            [face[0], face[1], face[2]].map(|i| Vec3::from_array(patch.positions_m[i as usize]));
        let face_normal = (b - a).cross(c - a);
        for &index in face {
            normals[index as usize] += face_normal;
        }
    }
    mesh.vertices
        .extend(patch.positions_m.iter().zip(normals).map(|(&v, n)| {
            let p = Vec3::from_array(v);
            let top = terrain.signed_height(p.xz());
            let normal = n.normalize_or(Vec3::Y);
            let shade = noise(p.xz() * Vec2::new(0.17, 0.24) + Vec2::splat(p.y * 0.19));
            let bedrock = p.y < top - 0.02 || normal.y < 0.67;
            let color = if bedrock {
                [
                    0.155 + shade * 0.035,
                    0.138 + shade * 0.026,
                    0.118 + shade * 0.018,
                ]
            } else {
                [0.095, 0.115, 0.055]
            };
            Vertex::new(p, normal, color, u32::from(bedrock))
        }));
    mesh.indices
        .extend(patch.triangle_indices.iter().map(|i| i + base));
}

fn road_height(road: &CookedInterchange, p: Vec2) -> Result<f32, String> {
    road.sample_below(p, 1.0)
        .filter(|hit| hit.id == SupportId::Overpass)
        .map(|hit| hit.position_m.y)
        .ok_or_else(|| format!("RockForge tunnel has no collector support at {p:?}"))
}

fn verify(road: &CookedInterchange, patch: &RoadPatchMesh) -> Result<TunnelReceipt, String> {
    for z in [SOUTH, TUNNEL_EXIT_Z_M - 0.75, TUNNEL_EXIT_Z_M, NORTH] {
        for x in [-1.8, 1.8] {
            let y = road_height(road, Vec2::new(x, z))?;
            if first_hit(patch, Vec3::new(x, y + 0.06, z), Vec3::Y).is_some() {
                return Err(format!("RockForge tunnel portal at z={z:.1} is covered"));
            }
        }
    }
    let mut min_headroom = f32::INFINITY;
    for z in 155..198 {
        for x in [-4.2, -1.8, 0.0, 1.8, 4.2] {
            let y = road_height(road, Vec2::new(x, z as f32))?;
            let roof = first_hit(patch, Vec3::new(x, y + 0.06, z as f32), Vec3::Y)
                .map(|distance| distance + 0.06);
            if let Some(clearance) = roof {
                min_headroom = min_headroom.min(clearance);
            }
            if (174..=186).contains(&z) && roof.is_none() {
                return Err(format!("RockForge tunnel roof is open at x={x:.1}, z={z}"));
            }
        }
    }
    let wall_y = road_height(road, Vec2::new(0.0, CHECK_Z))? + 1.3;
    let center = Vec3::new(0.0, wall_y, CHECK_Z);
    let min_wall_distance = [Vec3::X, Vec3::NEG_X]
        .into_iter()
        .map(|direction| first_hit(patch, center, direction).unwrap_or(0.0))
        .fold(f32::INFINITY, f32::min);
    let camera_roof_clearance = first_hit(patch, CAMERA, Vec3::Y).unwrap_or(0.0);
    if min_headroom < 4.7 || min_wall_distance < 5.8 || camera_roof_clearance < 2.0 {
        return Err(format!(
            "RockForge tunnel clearance too small: roof {min_headroom:.2} m, wall {min_wall_distance:.2} m, camera {camera_roof_clearance:.2} m"
        ));
    }
    Ok(TunnelReceipt {
        triangles: patch.triangle_indices.len() / 3,
        min_headroom,
        min_wall_distance,
        camera_roof_clearance,
    })
}

fn first_hit(mesh: &RoadPatchMesh, origin: Vec3, direction: Vec3) -> Option<f32> {
    mesh.triangle_indices
        .chunks_exact(3)
        .filter_map(|face| {
            let [a, b, c] =
                [face[0], face[1], face[2]].map(|i| Vec3::from_array(mesh.positions_m[i as usize]));
            let along = b - a;
            let across = c - a;
            let perpendicular = direction.cross(across);
            let det = along.dot(perpendicular);
            if det.abs() < 0.000001 {
                return None;
            }
            let from_a = origin - a;
            let u = from_a.dot(perpendicular) / det;
            let cross = from_a.cross(along);
            let v = direction.dot(cross) / det;
            let distance = across.dot(cross) / det;
            (u >= -0.0001 && v >= -0.0001 && u + v <= 1.0001 && distance > 0.0001)
                .then_some(distance)
        })
        .reduce(f32::min)
}
