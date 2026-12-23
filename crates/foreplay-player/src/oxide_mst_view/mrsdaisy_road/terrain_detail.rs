// SPDX-License-Identifier: MPL-2.0
//! Refine the shared terrain only where an authored corridor alters its shape.

use std::collections::HashMap;

use bevy_math::{Quat, Vec2, Vec3};
use foreplay_terrain::roads::support::{refined_height, triangle_height, triangle_indices};

use super::{
    END_BLEND_M, Heightfield, Placement, Profile, STYLE, crossing_wear, grade_profile, scene_art,
    smoothstep, traveled_offset, windrow,
};
use crate::oxide_mst_view::ParsedFpmMesh;
use crate::oxide_mst_view::TerrainVertex;

const SUBDIVISIONS: usize = 8;
const SIDE: usize = SUBDIVISIONS + 1;

#[derive(Clone, Copy, Debug, Default)]
struct Knot {
    y: f32,
    material: [f32; 4],
}

#[derive(Debug)]
pub(in crate::oxide_mst_view) struct RoadTile {
    knots: Box<[Knot; SIDE * SIDE]>,
}

#[derive(Debug)]
pub(in crate::oxide_mst_view) struct RoadDetail {
    tiles: HashMap<(usize, usize), RoadTile>,
}

impl RoadDetail {
    pub(super) fn bake(terrain: &Heightfield, placement: &Placement, elevation: &[f32]) -> Self {
        let mut charts = vec![None; terrain.width * terrain.height];
        let point = |x: usize, z: usize| {
            Vec2::new(
                terrain.origin.x + x as f32 * terrain.step_x,
                terrain.origin.z + z as f32 * terrain.step_z,
            )
        };
        for (z, row) in charts.chunks_exact_mut(terrain.width).enumerate() {
            for (x, sample) in row.iter_mut().enumerate() {
                *sample = placement
                    .profile(point(x, z))
                    .map(|profile| profile.chart());
            }
        }
        let mut tiles = HashMap::new();
        for iz in 0..terrain.height - 1 {
            for ix in 0..terrain.width - 1 {
                let first = iz * terrain.width + ix;
                let [Some(a), Some(b), Some(c), Some(d)] = [
                    charts[first],
                    charts[first + 1],
                    charts[first + terrain.width],
                    charts[first + terrain.width + 1],
                ] else {
                    continue;
                };
                // Leave a cell of unchanged terrain between the shaped surface
                // and the join to metre-scale terrain.
                let margin = terrain.step_x.hypot(terrain.step_z);
                if ![a, b, c, d].into_iter().any(|chart| {
                    let p = profile(placement, chart);
                    chart.z <= END_BLEND_M + margin
                        && chart.y.abs()
                            <= p.edge_m() + STYLE.shoulder_m + STYLE.transition_m + margin
                }) {
                    continue;
                }
                let base = [
                    terrain.height_at_grid(ix, iz),
                    terrain.height_at_grid(ix + 1, iz),
                    terrain.height_at_grid(ix, iz + 1),
                    terrain.height_at_grid(ix + 1, iz + 1),
                ];
                let charts = [a, b, c, d];
                let apron = std::array::from_fn(|i| {
                    grade_profile(&profile(placement, charts[i]), elevation, base[i], true)
                });
                let mut knots = Box::new([Knot::default(); SIDE * SIDE]);
                for (z, row) in knots.chunks_exact_mut(SIDE).enumerate() {
                    let v = z as f32 / SUBDIVISIONS as f32;
                    for (x, knot) in row.iter_mut().enumerate() {
                        let u = x as f32 / SUBDIVISIONS as f32;
                        // A continuous metric chart avoids repeated closest-point
                        // searches for every sub-metre render and collision vertex.
                        let chart = a.lerp(b, u).lerp(c.lerp(d, u), v);
                        let p = profile(placement, chart);
                        let upstream = triangle_height(base, u, v);
                        let [packed, gravel] = p.material_weights();
                        let finish = smoothstep(5.0, 7.0, chart.x);
                        let graded = triangle_height(apron, u, v);
                        let worn =
                            grade_profile(&p, elevation, upstream, false) + erosion_relief(&p);
                        let shaped = shape_center(&p, elevation, upstream, worn);
                        knot.y = graded + (shaped - graded) * finish;
                        let worn_offset = chart.y - traveled_offset(chart.x);
                        knot.material = [packed, gravel, chart.x, worn_offset];
                    }
                }
                tiles.insert((ix, iz), RoadTile { knots });
            }
        }
        Self { tiles }
    }

    pub(in crate::oxide_mst_view) fn tile(&self, ix: usize, iz: usize) -> Option<&RoadTile> {
        self.tiles.get(&(ix, iz))
    }
}

fn profile(placement: &Placement, chart: Vec3) -> Profile {
    Profile {
        station: placement.survey.station(chart.x),
        offset_m: chart.y,
        beyond_end_m: chart.z,
    }
}

pub(super) fn value_noise(p: Vec2) -> f32 {
    let cell = p.floor().as_ivec2();
    let f = p - p.floor();
    let w = f * f * (Vec2::splat(3.0) - 2.0 * f);
    let hash = |x: i32, z: i32| {
        scene_art::hash((x as u32).wrapping_mul(0x1b87_3593) ^ (z as u32).wrapping_mul(0x85eb_ca6b))
    };
    let row = |z| hash(cell.x, z) * (1.0 - w.x) + hash(cell.x + 1, z) * w.x;
    row(cell.y) * (1.0 - w.y) + row(cell.y + 1) * w.y
}

/// The exposed gravel forms clustered deposits on the bank. Share the
/// distribution with the displacement and the placement of individual chips.
pub(super) fn deposition(s: f32, d: f32) -> f32 {
    let p = Vec2::new(s * 1.45, d * 2.1);
    0.69 * value_noise(p) + 0.31 * value_noise(p * 2.13 + Vec2::new(23.1, -41.7))
}

fn erosion_relief(profile: &Profile) -> f32 {
    let s = profile.station.distance_m;
    let d = profile.offset_m;
    let outside = d.abs() - profile.edge_m();
    let wear = crossing_wear(s, d);
    let wheel_chart = d - traveled_offset(s);
    let verge = smoothstep(-0.37, 1.15, outside) * (1.0 - smoothstep(2.1, 4.7, outside));
    let end = 1.0 - smoothstep(0.0, 2.4, profile.beyond_end_m);
    // Small corrugations on the carriageway. Larger ridges and pockets appear
    // outside the wheel paths where runoff cuts into the exposed bank.
    let washboard = (s * 8.1 + 0.95 * (d * 3.7 + s * 0.57).sin()).sin() * 0.007;
    let settled = (s * 1.64 - d * 3.9).sin() * (s * 0.37 + d * 2.61).sin() * 0.016;
    let eroded_bank = (deposition(s, d) - 0.44) * 0.32;
    let (ridge, rise) = windrow(profile.station, d.signum());
    let from_ridge = d.abs() - ridge;
    let ridge_length = 0.75 + 0.17 * (s * 0.81).sin();
    let ridge_t = if from_ridge < 0.0 {
        from_ridge.abs() / ridge_length
    } else {
        from_ridge / 1.17
    };
    let displaced_gravel = rise * (1.0 - smoothstep(0.05, 1.0, ridge_t));
    let stone_bed =
        (deposition(s, d) - 0.48) * 0.155 + (value_noise(Vec2::new(s, d) * 5.7) - 0.5) * 0.071;
    let broken_edge = stone_bed * (1.0 - smoothstep(0.12, 1.0, ridge_t)) * (1.0 - wear);
    let center_pile = (0.036 + 0.099 * deposition(s * 0.83, wheel_chart))
        * (1.0 - smoothstep(0.07, 0.43, wheel_chart.abs()))
        * smoothstep(6.8, 9.0, s)
        * (1.0 - 0.88 * wear);
    let wash_cut = 0.034 * wear * (1.0 - smoothstep(1.1, 2.8, wheel_chart.abs()));
    ((washboard + settled).mul_add(
        (1.0 - smoothstep(0.0, 0.84, outside)) * (1.0 - 0.65 * wear),
        eroded_bank * verge,
    ) + displaced_gravel
        + broken_edge
        + center_pile
        - wash_cut)
        * end
}

struct CenterShape {
    weight: f32,
    crest: f32,
    saddle: f32,
}

fn center_shape(s: f32, d: f32) -> CenterShape {
    let across = d - traveled_offset(s);
    let width = 0.52 + 0.06 * ((s - 9.4) * 0.75).sin();
    let inner = 1.0 - smoothstep(width, STYLE.wheel_offset_m, across.abs());
    let approach = smoothstep(8.15, 9.10, s) * (1.0 - smoothstep(19.5, 21.0, s));
    // The existing oblique wear field cuts through the center and into the
    // near edges of the ruts. Low wear leaves a short, skewed gravel crest.
    let saddle = smoothstep(0.28, 0.76, crossing_wear(s, d));
    let along = s - 11.2 - 0.67 * (across - 0.24);
    let crest_length = smoothstep(-1.18, -0.15, along) * (1.0 - smoothstep(0.10, 1.15, along));
    let crest_axis = 0.24 + 0.086 * ((s - 11.2) * 1.4).sin();
    let from_axis = across - crest_axis;
    let crest_width = if from_axis < 0.0 { 0.49 } else { 0.29 };
    let crest =
        crest_length * (1.0 - smoothstep(0.045, crest_width, from_axis.abs())) * (1.0 - saddle);
    CenterShape {
        weight: approach * inner,
        crest,
        saddle,
    }
}

fn center_pockets(s: f32, across: f32, shape: &CenterShape) -> f32 {
    // Stretch the exposed pockets along the wheel path and let smaller
    // deposits break their edges. The compacted apron and cross-drain stay clean.
    let skew = across + 0.11 * (s * 1.4).sin();
    let broad = value_noise(Vec2::new(s * 1.35 + 27.6, skew * 5.8 - 19.3));
    let ragged = value_noise(Vec2::new(s * 4.4 + 8.4, skew * 13.1 + 6.2));
    let patch = smoothstep(0.39, 0.68, 0.69 * broad + 0.31 * ragged);
    let worn_apron = smoothstep(0.18, 0.85, (s - 9.4).abs());
    let near_crown = 1.0 - smoothstep(0.40, 0.55, across.abs());
    let exposure = (0.74 * patch * worn_apron + 0.72 * shape.crest).clamp(0.0, 1.0);
    exposure * near_crown * (1.0 - shape.saddle)
}

fn shape_center(profile: &Profile, elevation: &[f32], upstream: f32, worn: f32) -> f32 {
    let s = profile.station.distance_m;
    let center = traveled_offset(s);
    let d = profile.offset_m;
    let shape = center_shape(s, d);
    if shape.weight <= 0.0 {
        return worn;
    }
    let rut_floor = |side| {
        let rut = Profile {
            station: profile.station,
            offset_m: center + side * STYLE.wheel_offset_m,
            beyond_end_m: profile.beyond_end_m,
        };
        grade_profile(&rut, elevation, upstream, false) + erosion_relief(&rut)
    };
    let left = rut_floor(-1.0);
    let right = rut_floor(1.0);
    let across = d - center;
    let between = (0.5 + across / (2.0 * STYLE.wheel_offset_m)).clamp(0.0, 1.0);
    let floor = left + (right - left) * between;
    let grit = deposition(s * 1.4, across * 1.6);
    let packed = (0.007 + 0.014 * grit) * (1.0 - shape.saddle);
    let ridge = shape.crest * (0.158 + 0.040 * grit);
    let cut = 0.018 * shape.saddle * (1.0 - smoothstep(0.20, 0.77, across.abs()));
    let pockets = center_pockets(s, across, &shape);
    let chip_bed = value_noise(Vec2::new(s * 5.7 - 7.1, across * 9.6 + 15.3));
    let pocket_relief = 0.037 * (chip_bed - 0.5) * pockets;
    let target = floor + packed + ridge - cut + pocket_relief;
    worn + (target - worn) * shape.weight
}

pub(super) fn center_chip_coverage(s: f32, d: f32, worn: f32) -> f32 {
    let shape = center_shape(s, d);
    let legacy = 1.0 - 0.78 * worn;
    let exposed = (0.14 + 0.85 * shape.crest) * (1.0 - 0.89 * shape.saddle);
    legacy + (exposed - legacy) * shape.weight
}

pub(super) fn center_pocket_coverage(s: f32, d: f32) -> f32 {
    let shape = center_shape(s, d);
    shape.weight * center_pockets(s, d - traveled_offset(s), &shape) * 0.87
}

pub(super) fn append_chip(
    mesh: &mut ParsedFpmMesh,
    center: Vec3,
    ground_normal: Vec3,
    radius: f32,
    seed: u32,
) {
    let hash = |salt| scene_art::hash(seed + salt);
    const CORNERS: usize = 7;
    let aspect = 0.48 + 0.49 * hash(7);
    let thickness = 0.28 + 0.36 * hash(8);
    // Press most fragments into the soil. Larger pieces have a wider range
    // of exposed faces where the bank has been cut.
    let burial = if radius >= 0.09 {
        0.12 + 0.22 * hash(105)
    } else {
        0.24 + 0.24 * hash(105)
    };
    let origin = center - ground_normal * (radius * thickness * burial);
    let yaw = hash(0) * std::f32::consts::TAU;
    let seat = Quat::from_rotation_arc(Vec3::Y, ground_normal)
        * Quat::from_rotation_y(yaw)
        * Quat::from_rotation_z((hash(9) - 0.5) * 0.32);
    let ring: [Vec3; CORNERS] = std::array::from_fn(|i| {
        let salt = 11 + i as u32 * 5;
        let angle = (i as f32 + 0.66 * (hash(salt) - 0.5)) * std::f32::consts::TAU / CORNERS as f32;
        let p = Vec2::from_angle(angle) * radius * (0.64 + 0.36 * hash(salt + 1));
        Vec3::new(p.x, -radius * (0.24 + 0.17 * hash(salt + 2)), p.y * aspect)
    });
    let bevel = std::array::from_fn::<_, CORNERS, _>(|i| {
        let p = ring[i];
        let edge = 0.62 + 0.20 * hash(100 + i as u32);
        p * Vec3::new(edge, 0.23, edge)
            + radius * Vec3::new(0.07, thickness - p.x / radius * 0.12, -0.04)
    });
    let tip = radius
        * Vec3::new(
            (hash(1) - 0.5) * 0.58,
            thickness + 0.05,
            (hash(3) - 0.5) * 0.28,
        );
    for i in 0..CORNERS {
        let j = (i + 1) % CORNERS;
        for triangle in [
            [ring[i], bevel[i], ring[j]],
            [ring[j], bevel[i], bevel[j]],
            [bevel[i], tip, bevel[j]],
        ] {
            let [a, b, c] = triangle;
            let normal = (b - a).cross(c - a).normalize_or(Vec3::Y);
            let base = mesh.positions.len() as u32;
            for p in triangle {
                mesh.positions.push((origin + seat * p).to_array());
                mesh.normals.push((seat * normal).to_array());
                mesh.uvs.push([
                    hash(4),
                    (p.y / (radius * thickness) - burial).clamp(0.0, 1.0),
                ]);
            }
            mesh.indices.extend_from_slice(&[base, base + 1, base + 2]);
        }
    }
}

impl RoadTile {
    pub(in crate::oxide_mst_view) fn sample_height(&self, x: f32, z: f32) -> f32 {
        refined_height(SUBDIVISIONS, x, z, |i| self.knots[i].y)
    }

    pub(in crate::oxide_mst_view) fn mesh_into(
        &self,
        terrain: &Heightfield,
        ix: usize,
        iz: usize,
        vertices: &mut Vec<TerrainVertex>,
        indices: &mut Vec<u32>,
    ) {
        let first = vertices.len() as u32;
        for (i, knot) in self.knots.iter().enumerate() {
            let wx = terrain.origin.x
                + (ix as f32 + (i % SIDE) as f32 / SUBDIVISIONS as f32) * terrain.step_x;
            let wz = terrain.origin.z
                + (iz as f32 + (i / SIDE) as f32 / SUBDIVISIONS as f32) * terrain.step_z;
            let n = terrain.road_normal(wx, wz, knot.y);
            vertices.push(TerrainVertex {
                pos: [wx, knot.y, wz],
                normal: n.to_array(),
                uv: [wx * 0.14, wz * 0.14],
                road: knot.material,
            });
        }
        for z in 0..SUBDIVISIONS {
            for x in 0..SUBDIVISIONS {
                let a = first + (z * SIDE + x) as u32;
                let c = a + SIDE as u32;
                indices.extend_from_slice(&triangle_indices([a, a + 1, c, c + 1]));
            }
        }
    }
}
