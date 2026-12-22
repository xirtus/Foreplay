// SPDX-License-Identifier: MPL-2.0

//! Render-only reconstruction of the Neptune surf. The shallow-water grid
//! still owns depth, terrain contact, force, foam history and wetness.
//!
//! Design reference: Foreplay Triton RT c53ac8c,`shaders/live/ocean_surface.wgsl`
//! (`cs_curl`, `vs_curl`). Triton follows a common crest phase across stations,
//! staggers the peel along it and lands a curved sheet on the receiving
//! surface. Here the crest phase is estimated from measured Neptune shoulder
//! support. No source shader code is copied.

use bevy_math::{Vec2, Vec3};
use neptune::ShallowWaterGrid;

const GRAVITY: f32 = 9.81;
const ARC: usize = 12;
const MIN_WATER: f32 = 0.024;
const FILTER: [f32; 5] = [1.0, 4.0, 6.0, 4.0, 1.0];

#[derive(Clone, Copy, Default)]
pub(super) struct BreakerVertex {
    pub position: Vec3,
    pub normal: Vec3,
    pub foam: f32,
    pub uv: [f32; 2],
}

#[derive(Clone, Copy)]
struct Front {
    z: f32,
    time_s: f32,
    opacity: f32,
}

#[derive(Clone, Copy, Default)]
struct Station {
    z: f32,
    strength: f32,
}

#[derive(Default)]
pub(super) struct ShoreBreakers {
    /// Filtered sea level sampled at the original Neptune cell centers.
    pub surface: Vec<f32>,
    /// Cove-local lip vertices and triangle indices. The main surface
    /// remains visible before and behind the overturned tongue.
    pub vertices: Vec<BreakerVertex>,
    pub indices: Vec<u32>,
    weighted: Vec<[f32; 2]>,
    support: Vec<f32>,
    band: Vec<f32>,
    stations: Vec<Station>,
    front: Option<Front>,
}

impl ShoreBreakers {
    pub(super) fn update(&mut self, grid: &ShallowWaterGrid, time_s: f32) {
        self.reconstruct(grid);
        self.vertices.clear();
        self.indices.clear();
        let Some(front) = self.track_front(grid, time_s) else {
            return;
        };
        self.fit_stations(grid, front);
        self.draw_sheet(grid, front, time_s);
    }

    pub(super) fn crest_z(&self) -> Option<f32> {
        self.front.map(|front| front.z)
    }

    fn reconstruct(&mut self, grid: &ShallowWaterGrid) {
        let width = grid.width;
        let height = grid.height;
        let count = width * height;
        self.weighted.resize(count, [0.0; 2]);
        self.surface.resize(count, 0.0);
        self.support.resize(count, 0.0);

        // Normalized convolution prevents the rock's raster elevation
        // entering the water surface. In deeper cells an 0.8 m footprint
        // removes the stairsteps while preserving the resolved crest.
        let eligible = |x: usize, z: usize| {
            !grid.is_cell_solid(x, z) && grid.water_depth[z * width + x] > MIN_WATER
        };
        for z in 0..height {
            for x in 0..width {
                let mut weight = 0.0;
                let mut sum = 0.0;
                for (i, w) in FILTER.iter().copied().enumerate() {
                    let sx = offset(x, i, width);
                    if eligible(sx, z) {
                        weight += w;
                        sum += w * grid.surface_elevation(sx, z);
                    }
                }
                self.weighted[z * width + x] = [sum, weight];
            }
        }
        for z in 0..height {
            for x in 0..width {
                let i = z * width + x;
                let depth = grid.water_depth[i];
                let rock = grid.is_cell_solid(x, z)
                    || grid.effective_bed_height(x, z) > grid.bed_height[i] + 0.03;
                let mut sum = 0.0;
                let mut weight = 0.0;
                for (j, w) in FILTER.iter().copied().enumerate() {
                    let [partial, normalization] = self.weighted[offset(z, j, height) * width + x];
                    sum += w * partial;
                    weight += w * normalization;
                }
                self.support[i] = weight / 256.0;
                let raw = grid.surface_elevation(x, z);
                if !rock && depth <= MIN_WATER {
                    self.surface[i] = raw;
                } else if weight > 0.0 {
                    let filtered = sum / weight;
                    self.surface[i] = if rock || !eligible(x, z) {
                        if depth < MIN_WATER || grid.is_cell_solid(x, z) {
                            filtered
                        } else {
                            // The coarse raster marks the crest of a low,
                            // overtoppable rock. Real mesh depth clips the
                            // render sheet without creating an edge wall.
                            filtered.max(raw - 0.05)
                        }
                    } else {
                        // Keep the last thin swash sheet adjacent to the
                        // actual wet/dry boundary, including its recession.
                        let blend = 0.25 + 0.67 * smoothstep(0.04, 0.32, depth);
                        raw + (filtered - raw) * blend
                    };
                } else if rock {
                    self.surface[i] = 0.0;
                } else {
                    self.surface[i] = raw;
                }
            }
        }
    }

    fn track_front(&mut self, grid: &ShallowWaterGrid, time_s: f32) -> Option<Front> {
        let first = grid.cell_world_center(0, 0);
        let pitch = grid.cell_size;
        let width = grid.width;
        self.band.resize(grid.height, 0.0);
        for z in 0..grid.height {
            let center_z = first.y + z as f32 * pitch;
            if !(-16.0..-1.9).contains(&center_z) {
                self.band[z] = 0.0;
                continue;
            }
            let mut evidence = 0.0;
            let mut weight = 0.0;
            for x in (0..width).step_by(2) {
                let world_x = first.x + x as f32 * pitch;
                let lateral = 1.0 - smoothstep(14.0, 21.0, world_x.abs());
                let sample_z = center_z + approach_offset(world_x);
                evidence += lateral * self.shoulder(grid, x, sample_z);
                weight += lateral;
            }
            self.band[z] = evidence / weight.max(1.0);
        }
        let previous = self
            .front
            .filter(|front| time_s >= front.time_s && time_s - front.time_s < 0.4);
        let dt = previous.map_or(0.0, |front| time_s - front.time_s);
        let predicted = previous.map(|front| {
            let celerity = (GRAVITY * (0.15 * -front.z).clamp(0.30, 2.1)).sqrt();
            front.z + celerity * dt * 0.87
        });
        let mut selected = None;
        let mut score = 0.0_f32;
        for i in 1..self.band.len() - 1 {
            let measured = 0.25 * self.band[i - 1] + 0.50 * self.band[i] + 0.25 * self.band[i + 1];
            let z = first.y + i as f32 * pitch;
            let continuity = predicted.map_or(1.0, |center| {
                0.13 + 0.87 * (1.0 - smoothstep(0.40, 2.2, (z - center).abs()))
            });
            if measured > 0.019 && measured * continuity > score {
                score = measured * continuity;
                selected = Some(i);
            }
        }
        let next = selected.map(|i| {
            let [before, middle, after] = [self.band[i - 1], self.band[i], self.band[i + 1]];
            let curvature = before - 2.0 * middle + after;
            let correction = if curvature < -1e-6 {
                (0.5 * (before - after) / curvature).clamp(-0.5, 0.5)
            } else {
                0.0
            };
            let measured_z = first.y + (i as f32 + correction) * pitch;
            let confidence = smoothstep(0.019, 0.11, middle.max(0.5 * (before + after)));
            let same_front = predicted.is_some_and(|center| (measured_z - center).abs() < 1.9);
            let (z, opacity) = match (previous, predicted) {
                (Some(last), Some(center)) if same_front => {
                    let position_gain = 1.0 - (-6.0 * dt).exp();
                    let travel = (measured_z - center).clamp(-0.85, 0.85);
                    let z = (center + travel * position_gain).max(last.z - 0.25 * dt);
                    let opacity_gain = 1.0 - (-11.0 * dt).exp();
                    (z, last.opacity + opacity_gain * (confidence - last.opacity))
                }
                (Some(last), Some(center)) if last.opacity > 0.10 => {
                    (center, last.opacity * (-13.0 * dt).exp())
                }
                (Some(_), _) => (measured_z, 0.30 * confidence),
                _ => (measured_z, confidence),
            };
            Front { z, time_s, opacity }
        });
        self.front = next.or_else(|| {
            let last = previous?;
            (last.opacity > 0.025).then(|| Front {
                z: predicted.unwrap_or(last.z),
                time_s,
                opacity: last.opacity * (-12.0 * dt).exp(),
            })
        });
        self.front.filter(|front| front.opacity > 0.025)
    }

    fn shoulder(&self, grid: &ShallowWaterGrid, x: usize, z: f32) -> f32 {
        let p = grid.cell_world_center(x, 0);
        let row = ((z - p.y) / grid.cell_size).round() as isize;
        if row < 3 || row >= grid.height as isize - 4 {
            return 0.0;
        }
        let row = row as usize;
        let i = row * grid.width + x;
        let below = self.surface[i + 3 * grid.width];
        let above = self.surface[i - 2 * grid.width];
        let crest = self.surface[i];
        let depth = grid.water_depth[i];
        if depth < 0.18 || grid.is_cell_solid(x, row) {
            return 0.0;
        }
        // Require an elevated, shoreward-moving shoulder with a steep
        // falling face. Test the upstream face before it meets a solid.
        let flow = (0.5 * (grid.flux_z[i] + grid.flux_z[i - grid.width]) / depth).max(0.0);
        let steepness = ((crest - below) / (3.0 * grid.cell_size)).max(0.0);
        let back = smoothstep(-0.16, 0.05, crest - above);
        let wet_support = smoothstep(0.25, 0.70, self.support[i]);
        (steepness - 0.05).max(0.0).min(0.65)
            * back
            * smoothstep(0.02, 0.34, crest)
            * smoothstep(0.15, 0.85, flow)
            * wet_support
    }

    fn fit_stations(&mut self, grid: &ShallowWaterGrid, front: Front) {
        let first = grid.cell_world_center(0, 0);
        self.stations.resize(grid.width, Station::default());
        for x in 0..grid.width {
            let world_x = first.x + x as f32 * grid.cell_size;
            let center = front.z + approach_offset(world_x);
            let mut offset_sum = 0.0;
            let mut measure = 0.0;
            let mut shoulder = 0.0_f32;
            for step in -4..=4 {
                let correction = step as f32 * grid.cell_size;
                let sample = self.shoulder(grid, x, center + correction);
                let weight = sample * (1.0 - (correction / 2.0).powi(2)).max(0.12);
                measure += weight;
                offset_sum += correction * weight;
                shoulder = shoulder.max(sample);
            }
            let delta = offset_sum / measure.max(0.09);
            self.stations[x] = Station {
                z: center + delta.clamp(-1.1, 1.1),
                strength: shoulder,
            };
        }
    }

    fn draw_sheet(&mut self, grid: &ShallowWaterGrid, front: Front, time_s: f32) {
        let width = grid.width;
        let first = grid.cell_world_center(0, 0);
        let pitch = grid.cell_size;
        self.vertices.reserve(width * (ARC + 1));
        for x in 0..width {
            let world_x = first.x + x as f32 * pitch;
            let mut root_z = 0.0;
            let mut support = 0.0;
            for (i, w) in FILTER.iter().copied().enumerate() {
                let station = self.stations[offset(x, i, width)];
                root_z += w * station.z / 16.0;
                support += w * station.strength / 16.0;
            }
            let shifted_z = root_z - 0.20;
            let root = Vec2::new(world_x, shifted_z);
            let peel_phase =
                0.48 * world_x - 1.07 * time_s + 0.38 * (0.28 * world_x + time_s).sin();
            let peel = 0.5 + 0.5 * peel_phase.cos();
            let group = 0.34 + 0.66 * smoothstep(0.13, 0.85, peel);
            let shoulder = smoothstep(0.025, 0.21, support);
            let bound = 1.0 - smoothstep(16.0, 22.0, world_x.abs());
            let axis = Vec2::new(-0.185 - 0.122 * (world_x * 0.27).cos(), 1.0).normalize();
            let root_y = self.sample(grid, root) - 0.058;
            let clearance = self.clearance(grid, root, axis);
            let load = shoulder * front.opacity * group * bound * clearance;
            // A pouring sheet follows gravity; align root and endpoint to
            // the same filtered surface and correct the downstream sample.
            let launch = (0.55 + 1.24 * shoulder) * (0.74 + 0.26 * peel);
            let horizontal = 1.35 + 1.15 * shoulder;
            let mut flight = fall_time(launch, root_y - self.sample(grid, root + axis * 0.76));
            for _ in 0..2 {
                let receiving = self.sample(grid, root + axis * (flight * horizontal));
                flight = 0.45 * flight + 0.55 * fall_time(launch, root_y - receiving);
            }
            let landing = horizontal * flight;
            let receiver_y = self.sample(grid, root + axis * landing) - 0.054;
            let gravity_correction =
                receiver_y - (root_y + launch * flight - 0.5 * GRAVITY * flight * flight);
            let turn = 0.30 + 0.88 * peel * shoulder;

            for v in 0..=ARC {
                let u = v as f32 / ARC as f32;
                // A positive throw rounds the forward edge. In the strongest
                // portions the curve can turn back at the tip.
                let travel = u * landing * (1.0 + turn * (1.0 - u));
                let t = u * flight;
                let xz = root + axis * travel;
                let y = root_y + launch * t - 0.5 * GRAVITY * t * t + u * gravity_correction;
                self.vertices.push(BreakerVertex {
                    position: Vec3::new(xz.x, y, xz.y),
                    normal: Vec3::Y,
                    foam: load * (0.70 + 0.30 * peel),
                    uv: [world_x, u],
                });
            }
        }
        for x in 0..width {
            for v in 0..=ARC {
                let k = x * (ARC + 1) + v;
                let across = self.vertices[(x + 1).min(width - 1) * (ARC + 1) + v].position
                    - self.vertices[x.saturating_sub(1) * (ARC + 1) + v].position;
                let along = self.vertices[x * (ARC + 1) + (v + 1).min(ARC)].position
                    - self.vertices[x * (ARC + 1) + v.saturating_sub(1)].position;
                self.vertices[k].normal = along.cross(across).try_normalize().unwrap_or(Vec3::Y);
                if (x + 1 < width && v < ARC)
                    && self.vertices[k].foam.max(self.vertices[k + ARC + 1].foam) > 0.007
                {
                    let a = k as u32;
                    let b = a + ARC as u32 + 1;
                    self.indices
                        .extend_from_slice(&[a, a + 1, b, b, a + 1, b + 1]);
                }
            }
        }
        if self.indices.is_empty() {
            self.vertices.clear();
        }
    }

    fn sample(&self, grid: &ShallowWaterGrid, point: Vec2) -> f32 {
        let cell = ((point - grid.cell_world_center(0, 0)) / grid.cell_size).clamp(
            Vec2::ZERO,
            Vec2::new((grid.width - 1) as f32, (grid.height - 1) as f32),
        );
        let x = cell.x.floor() as usize;
        let z = cell.y.floor() as usize;
        let nx = (x + 1).min(grid.width - 1);
        let nz = (z + 1).min(grid.height - 1);
        let h = |x, z| self.surface[z * grid.width + x];
        let tx = cell.x.fract();
        let tz = cell.y.fract();
        let a = h(x, z) + (h(nx, z) - h(x, z)) * tx;
        let b = h(x, nz) + (h(nx, nz) - h(x, nz)) * tx;
        a + (b - a) * tz
    }

    fn clearance(&self, grid: &ShallowWaterGrid, root: Vec2, axis: Vec2) -> f32 {
        let first = grid.cell_world_center(0, 0);
        let mut blocked = 0.0_f32;
        for forward in [0.0, 0.35, 0.75, 1.25] {
            let cell = ((root + axis * forward - first) / grid.cell_size).round();
            let x = (cell.x as usize).min(grid.width - 1);
            let z = (cell.y as usize).min(grid.height - 1);
            let solid_fraction = (-2..=2)
                .map(|dx| {
                    let column = x.saturating_add_signed(dx).min(grid.width - 1);
                    if grid.is_cell_solid(column, z) {
                        1.0
                    } else {
                        0.0
                    }
                })
                .sum::<f32>()
                * 0.2;
            blocked = blocked.max(solid_fraction);
        }
        1.0 - smoothstep(0.12, 0.80, blocked)
    }
}

fn offset(index: usize, tap: usize, length: usize) -> usize {
    (index + tap).saturating_sub(2).min(length - 1)
}

fn approach_offset(x: f32) -> f32 {
    // Alongshore phase of the offshore driver after the shallows slow its
    // apparent shoreward speed. The fit can shift to measured local flow.
    0.185 * x + 0.45 * (0.27 * x).sin()
}

fn fall_time(launch: f32, drop: f32) -> f32 {
    let discriminant = (launch * launch + 2.0 * GRAVITY * drop.clamp(-0.06, 0.78)).max(0.0);
    ((launch + discriminant.sqrt()) / GRAVITY).clamp(0.18, 0.60)
}

fn smoothstep(a: f32, b: f32, value: f32) -> f32 {
    let t = ((value - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn moving_crest_bridges_noisy_columns_and_lands_on_the_receiver() {
        let mut grid = ShallowWaterGrid::new(96, 56, 0.4, Vec2::new(-19.2, -19.2), 1.4);
        grid.bed_height.fill(-1.4);
        let mut breaker = ShoreBreakers::default();
        let mut previous = None;
        for frame in 0..45 {
            let time = frame as f32 / 30.0;
            for z in 0..grid.height {
                for x in 0..grid.width {
                    let p = grid.cell_world_center(x, z);
                    let i = z * grid.width + x;
                    // Alternate candidate rows without moving the incident
                    // phase so continuity depends on the fitted neighbor line.
                    let jitter = if (x + frame) % 2 == 0 { -0.48 } else { 0.48 };
                    let crest = -10.9 + 2.8 * time + approach_offset(p.x) + jitter;
                    let delta = p.y - crest;
                    let span = if delta > 0.0 { 0.93 } else { 2.1 };
                    let height = 0.74 * (-(delta / span).powi(2)).exp();
                    grid.water_depth[i] = 1.4 + height;
                    grid.flux_z[i] = grid.water_depth[i] * 1.15;
                }
            }
            breaker.update(&grid, time);
            let crest = breaker.crest_z().unwrap();
            if let Some(prior) = previous {
                let step: f32 = crest - prior;
                assert!((-0.02..0.21).contains(&step), "front jumped {step} m");
            }
            previous = Some(crest);
            assert!(breaker.indices.len() > 700);
            assert!(breaker.vertices.iter().all(|v| v.normal.is_normalized()));
            assert!(
                breaker
                    .indices
                    .iter()
                    .all(|&i| (i as usize) < breaker.vertices.len())
            );
            for pair in breaker
                .vertices
                .chunks_exact(ARC + 1)
                .collect::<Vec<_>>()
                .windows(2)
            {
                let [a, b] = [pair[0][0], pair[1][0]];
                assert!((a.position.z - b.position.z).abs() < 0.48);
            }
            let landing = breaker.vertices[(grid.width / 2) * (ARC + 1) + ARC].position;
            let receiver = breaker.sample(&grid, Vec2::new(landing.x, landing.z));
            assert!((landing.y - receiver + 0.054).abs() < 0.005);
            breaker.update(&grid, time);
            assert_eq!(breaker.crest_z(), Some(crest));
        }
        assert!(previous.unwrap() > -7.8);
    }
}
