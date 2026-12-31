// SPDX-License-Identifier: MPL-2.0
//! Phase changes on standing water and visual advection on Rainline's open creek.

use bevy_math::{Vec2, Vec3};
use neptune::ShallowWaterGrid;
use serde::Serialize;

use crate::rainline::{Mesh, Vertex, water::Creek};

pub(crate) const ICE_SURFACE: u32 = 72;
const ICE_DENSITY_RATIO: f32 = 0.917;
const DRAW_MIN_THICKNESS_M: f32 = 0.005;
const BEARING_MIN_THICKNESS_M: f32 = 0.025;
const MAX_THICKNESS_M: f32 = 0.34;
const MAX_FLOES: usize = 48;

/// Gameplay support receipt used by walking and future skate rigs.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub(crate) struct WinterIceContact {
    pub height_m: f32,
    pub normal: Vec3,
    pub thickness_m: f32,
    pub capacity_n: f32,
    pub carries_load: bool,
    pub skate_friction: f32,
}

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub(crate) struct SeasonalWaterReceipt {
    pub liquid_m3: f64,
    pub ice_water_equivalent_m3: f64,
    pub phase_balance_error_m3: f64,
    pub standing_ice_cells: usize,
}

/// Stefan-style growth moves a freezing front through the existing inventory.
/// Thaw uses a linear heat input. Callers advance accelerated climate in seconds.
pub(super) fn thermal_front(previous_m: f32, temp_c: f32, dt_s: f32) -> f32 {
    if !temp_c.is_finite() || !dt_s.is_finite() || dt_s <= 0.0 {
        return previous_m;
    }
    let cold = (-temp_c - 0.20).max(0.0);
    let warm = (temp_c - 0.10).max(0.0);
    if cold > 0.0 {
        (previous_m.powi(2) + 6.2e-7 * cold * dt_s)
            .sqrt()
            .min(MAX_THICKNESS_M)
    } else {
        (previous_m - 2.1e-5 * warm * dt_s).max(0.0)
    }
}

pub(super) fn valid_front(front_m: f32) -> bool {
    (0.0..=MAX_THICKNESS_M).contains(&front_m)
}

/// Exchange local liquid with the frozen layer. Pond inflow stays in Neptune
/// and only the available volume can become ice.
pub(super) fn apply_front(grid: &mut ShallowWaterGrid, ice: &mut [f32], front_m: f32) {
    for z in 0..grid.height {
        for x in 0..grid.width {
            let i = z * grid.width + x;
            let depth = grid.water_depth[i];
            let target = ice_inventory(front_m, depth + ice[i], grid.cell_world_center(x, z));
            if target == ice[i] {
                continue;
            }
            let remaining = (depth + (ice[i] - target)).max(0.0);
            if remaining < depth {
                // Captured liquid also leaves the moving-water momentum lanes.
                // On thaw, the melt re-enters without adding horizontal momentum.
                let mobile = remaining / depth;
                grid.flux_x[i] *= mobile;
                grid.flux_z[i] *= mobile;
            }
            grid.set_water_depth(x, z, remaining);
            ice[i] = target;
        }
    }
}

/// An authored standing bog uses this same partition against its seed inventory.
pub(super) fn ice_inventory(front_m: f32, total_m: f32, p: Vec2) -> f32 {
    let shelter = 0.88 + 0.12 * (p.x * 0.64 + (p.y * 0.83).sin()).sin();
    (front_m * ICE_DENSITY_RATIO * shelter).min(total_m)
}

fn ice_vertex(position: Vec3, normal: Vec3, thickness: f32, seed: f32) -> Vertex {
    let snow = (0.46 + 0.32 * (position.x * 1.73 + position.z * 0.81 + seed).sin())
        * (thickness / 0.16).clamp(0.10, 1.0);
    Vertex::new(
        position,
        normal,
        [(thickness / 0.18).clamp(0.0, 1.0), snow, 0.24],
        ICE_SURFACE,
    )
    .with_uv(position.x, position.z)
}

pub(super) fn standing_mesh(
    grid: &ShallowWaterGrid,
    sample_ice: impl Fn(usize, Vec2) -> f32,
    ice_is_already_debited: bool,
    mesh: &mut Mesh,
) {
    if grid.width < 2 || grid.height < 2 {
        return;
    }
    for z in 0..grid.height - 1 {
        for x in 0..grid.width - 1 {
            let patch = [(x, z), (x + 1, z), (x, z + 1), (x + 1, z + 1)].map(|(x, z)| {
                let p = grid.cell_world_center(x, z);
                let i = z * grid.width + x;
                let ice = sample_ice(i, p);
                let liquid = grid.water_depth[i] - if ice_is_already_debited { 0.0 } else { ice };
                let thickness = ice / ICE_DENSITY_RATIO;
                (
                    Vec3::new(p.x, grid.bed_height[i] + liquid + thickness, p.y),
                    thickness,
                )
            });
            for [a, b, c] in [[0, 2, 1], [1, 2, 3]] {
                let triangle = [patch[a], patch[b], patch[c]];
                let normal = (triangle[1].0 - triangle[0].0)
                    .cross(triangle[2].0 - triangle[0].0)
                    .normalize_or(Vec3::Y);
                // Clip exactly on the thickness contour rather than rasterizing
                // each cell into a square patch with hard hole edges.
                let mut points = [(Vec3::ZERO, 0.0); 4];
                let mut count = 0;
                let mut prev = triangle[2];
                for current in triangle {
                    let prev_visible = prev.1 >= DRAW_MIN_THICKNESS_M;
                    let visible = current.1 >= DRAW_MIN_THICKNESS_M;
                    if prev_visible != visible {
                        let t = (DRAW_MIN_THICKNESS_M - prev.1) / (current.1 - prev.1);
                        points[count] = (prev.0.lerp(current.0, t), DRAW_MIN_THICKNESS_M);
                        count += 1;
                    }
                    if visible {
                        points[count] = current;
                        count += 1;
                    }
                    prev = current;
                }
                for n in 1..count.saturating_sub(1) {
                    let start = mesh.vertices.len() as u32;
                    for (p, thick) in [points[0], points[n], points[n + 1]] {
                        mesh.vertices
                            .push(ice_vertex(p + Vec3::Y * 0.005, normal, thick, 0.0));
                    }
                    mesh.indices.extend([start, start + 1, start + 2]);
                }
            }
        }
    }
}

pub(super) fn standing_support(
    grid: &ShallowWaterGrid,
    p: Vec2,
    load_n: f32,
    contact_area_m2: f32,
    sample_ice: impl Fn(usize, Vec2) -> f32,
    ice_is_already_debited: bool,
) -> Option<WinterIceContact> {
    if !p.is_finite()
        || !load_n.is_finite()
        || load_n < 0.0
        || !contact_area_m2.is_finite()
        || contact_area_m2 <= 0.0
    {
        return None;
    }
    let q = (p - grid.origin_xz) / grid.cell_size - Vec2::splat(0.5);
    let index = q.floor();
    if index.min_element() < 0.0
        || index.x >= (grid.width - 1) as f32
        || index.y >= (grid.height - 1) as f32
    {
        return None;
    }
    let [x, z] = index.as_uvec2().to_array().map(|v| v as usize);
    let t = q - index;
    let samples = [(x, z), (x + 1, z), (x, z + 1), (x + 1, z + 1)].map(|(x, z)| {
        let i = z * grid.width + x;
        let ice = sample_ice(i, grid.cell_world_center(x, z));
        let liquid = grid.water_depth[i] - if ice_is_already_debited { 0.0 } else { ice };
        let thickness = ice / ICE_DENSITY_RATIO;
        (grid.bed_height[i] + liquid + thickness, thickness, liquid)
    });
    let (weights, gradient) = if t.x + t.y <= 1.0 {
        (
            [1.0 - t.x - t.y, t.x, t.y, 0.0],
            Vec2::new(samples[1].0 - samples[0].0, samples[2].0 - samples[0].0),
        )
    } else {
        (
            [0.0, 1.0 - t.y, 1.0 - t.x, t.x + t.y - 1.0],
            Vec2::new(samples[3].0 - samples[2].0, samples[3].0 - samples[1].0),
        )
    };
    let interpolate = |lane: fn((f32, f32, f32)) -> f32| {
        weights
            .iter()
            .zip(samples)
            .map(|(w, sample)| w * lane(sample))
            .sum::<f32>()
    };
    let thickness_m = interpolate(|s| s.1);
    if thickness_m < DRAW_MIN_THICKNESS_M {
        return None;
    }
    let height_m = interpolate(|s| s.0) + 0.005;
    let radius = (contact_area_m2 / std::f32::consts::PI).sqrt();
    let span = 0.18 + 1.25 * interpolate(|s| s.2).max(0.0);
    let capacity_n = 3.0e6 * thickness_m.powi(2) / (1.0 + span / radius);
    Some(WinterIceContact {
        height_m,
        normal: Vec3::new(-gradient.x, grid.cell_size, -gradient.y).normalize_or(Vec3::Y),
        capacity_n,
        thickness_m,
        carries_load: thickness_m >= BEARING_MIN_THICKNESS_M && capacity_n >= load_n,
        skate_friction: (0.061 - 0.18 * thickness_m).clamp(0.024, 0.061),
    })
}

#[derive(Clone, Copy)]
struct FloeKnot {
    position: Vec3,
    seconds: f32,
}

/// Immutable wet paths sampled from the actual cooked Neptune creek.
pub(crate) struct RiverFloes {
    lanes: Vec<Vec<FloeKnot>>,
}

impl RiverFloes {
    pub(crate) fn from_creek(creek: &Creek) -> Self {
        let mut lanes = Vec::new();
        // Follow both bank currents. A lane ends at a dry section, at a boulder
        // or at the waterfall lip rather than teleporting across an obstacle.
        for offset in [-2.35_f32, -1.1, 1.2, 2.45] {
            let mut lane = Vec::<FloeKnot>::new();
            for station in -104..109 {
                let z = station as f32 * 0.56;
                let point = Vec2::new(crate::rainline::river_x(z) + offset, z);
                let sample = if (-24.3..=-18.0).contains(&z) {
                    None
                } else {
                    creek.floe_flow_sample(point)
                };
                let Some((height, speed)) = sample else {
                    if lane.len() >= 9 {
                        lanes.push(std::mem::take(&mut lane));
                    } else {
                        lane.clear();
                    }
                    continue;
                };
                let position = Vec3::new(point.x, height, point.y);
                if lane
                    .last()
                    .is_some_and(|k| (k.position.y - height).abs() > 0.24)
                {
                    if lane.len() >= 9 {
                        lanes.push(std::mem::take(&mut lane));
                    } else {
                        lane.clear();
                    }
                }
                let seconds = lane.last().map_or(0.0, |last| {
                    last.seconds + last.position.distance(position) / speed
                });
                lane.push(FloeKnot { position, seconds });
            }
            if lane.len() >= 9 {
                lanes.push(lane);
            }
        }
        Self { lanes }
    }

    pub(crate) fn mesh(&self, temperature_c: f32, phase_seconds: f32) -> Mesh {
        let mut mesh = Mesh::default();
        if !temperature_c.is_finite() || !phase_seconds.is_finite() || temperature_c >= -0.40 {
            return mesh;
        }
        let cold = ((-temperature_c - 0.4) / 8.6).clamp(0.0, 1.0);
        let mut spawned = 0;
        for (lane_id, lane) in self.lanes.iter().enumerate() {
            let duration = lane
                .last()
                .expect("wet lane has at least nine knots")
                .seconds;
            let count = (duration / 11.0).ceil().clamp(1.0, 7.0) as usize;
            for i in 0..count {
                if spawned == MAX_FLOES {
                    return mesh;
                }
                let seed = (lane_id * 29 + i * 7) as f32;
                if ((seed * 1.53).sin() * 0.43 + 0.5) > cold {
                    continue;
                }
                let t = (phase_seconds + duration * (i as f32 + 0.26) / count as f32)
                    .rem_euclid(duration);
                let hi = lane
                    .partition_point(|k| k.seconds <= t)
                    .clamp(1, lane.len() - 1);
                let [a, b] = [lane[hi - 1], lane[hi]];
                let u = (t - a.seconds) / (b.seconds - a.seconds);
                let p = a.position.lerp(b.position, u);
                let entry_exit = (t.min(duration - t) * 0.85).clamp(0.0, 1.0);
                let radius =
                    (0.30 + 0.23 * (seed * 0.41).cos()) * (0.50 + 0.60 * cold) * entry_exit;
                if radius >= 0.05 {
                    floe(&mut mesh, p, radius, seed, phase_seconds);
                    spawned += 1;
                }
            }
        }
        mesh
    }
}

fn floe(mesh: &mut Mesh, p: Vec3, radius: f32, seed: f32, time: f32) {
    const CORNERS: u32 = 7;
    let thickness = 0.037 + 0.012 * (seed * 0.73).sin();
    let center = p + Vec3::Y * (0.027 + 0.006 * (seed + time * 2.4).sin());
    let start = mesh.vertices.len() as u32;
    mesh.vertices
        .push(ice_vertex(center, Vec3::Y, thickness, seed));
    for n in 0..CORNERS {
        let phase = n as f32 * std::f32::consts::TAU / CORNERS as f32;
        let angle = phase + seed * 1.24 + time * (0.10 + 0.06 * seed.cos());
        let r = radius * (0.72 + 0.23 * (seed * 0.44 + phase * 3.0).cos());
        mesh.vertices.push(ice_vertex(
            center + Vec3::new(r * angle.cos(), 0.0, r * angle.sin() * 0.83),
            Vec3::Y,
            thickness,
            seed,
        ));
        let here = start + 1 + n;
        let next = start + 1 + (n + 1) % CORNERS;
        mesh.indices.extend([start, next, here]);
    }
    for n in 0..CORNERS {
        let upper = mesh.vertices[(start + 1 + n) as usize];
        let lower = Vec3::from_array(upper.position) - Vec3::Y * thickness;
        mesh.vertices.push(ice_vertex(
            lower,
            (lower - center).with_y(0.0).normalize_or(Vec3::X),
            thickness,
            seed + 1.2,
        ));
        let next = (n + 1) % CORNERS;
        let [a, b] = [start + 1 + n, start + 1 + next];
        let [c, d] = [a + CORNERS, b + CORNERS];
        mesh.indices.extend([a, b, c, c, b, d]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn standing_ice_tracks_and_returns_water_and_supports_a_skate() {
        let mut grid = ShallowWaterGrid::new(8, 8, 0.25, Vec2::ZERO, 0.0);
        grid.water_depth.fill(0.27);
        let before = grid.total_volume();
        let mut ice = vec![0.0; grid.water_depth.len()];
        let front = thermal_front(0.0, -9.0, 4800.0);
        apply_front(&mut grid, &mut ice, front);
        assert!(ice.iter().all(|d| *d > 0.07));
        let support = standing_support(&grid, Vec2::ONE, 850.0, 0.02, |i, _| ice[i], true).unwrap();
        assert!(support.carries_load);
        assert!(
            !standing_support(&grid, Vec2::ONE, 400_000.0, 0.02, |i, _| ice[i], true)
                .unwrap()
                .carries_load
        );
        assert!(
            (before - grid.total_volume() - ice.iter().sum::<f32>() * 0.25 * 0.25).abs() < 2e-5
        );
        let mut mesh = Mesh::default();
        standing_mesh(&grid, |i, _| ice[i], true, &mut mesh);
        assert!(mesh.validate().is_ok());
        apply_front(&mut grid, &mut ice, thermal_front(front, 16.0, 9000.0));
        assert!(ice.iter().all(|d| *d == 0.0));
        assert!((before - grid.total_volume()).abs() < 2e-5);
        assert!(standing_support(&grid, Vec2::ONE, 850.0, 0.02, |i, _| ice[i], true).is_none());
    }

    #[test]
    fn river_floes_advect_and_remain_a_visual_overlay() {
        let river = RiverFloes {
            lanes: vec![
                (0..16)
                    .map(|i| FloeKnot {
                        position: Vec3::new(0.0, 1.0, i as f32),
                        seconds: i as f32,
                    })
                    .collect(),
            ],
        };
        assert!(river.mesh(8.0, 2.0).indices.is_empty());
        let a = river.mesh(-12.0, 2.0);
        let b = river.mesh(-12.0, 3.0);
        assert!(a.validate().is_ok() && b.validate().is_ok());
        assert!(a.vertices.len() < MAX_FLOES * 16);
        assert!((b.vertices[0].position[2] - a.vertices[0].position[2] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn winter_floes_use_the_cooked_creek_without_freezing_the_channel() {
        let creek = Creek::build(&[]).unwrap();
        let before = creek.volume_m3();
        let surface = RiverFloes::from_creek(&creek);
        let ice = surface.mesh(-12.0, 4.5);
        assert!(ice.validate().is_ok());
        assert!(ice.vertices.len() < MAX_FLOES * 16);
        let [x, _, z] = ice.vertices[0].position;
        assert!(creek.depth_at(Vec2::new(x, z)).unwrap() > 0.1);
        assert!(creek.depth_at(Vec2::new(crate::rainline::river_x(9.0), 9.0)).unwrap() > 0.1);
        assert_eq!(creek.volume_m3(), before);
        assert!(surface.mesh(8.0, 4.5).indices.is_empty());
    }
}
