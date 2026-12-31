// SPDX-License-Identifier: MPL-2.0
//! Reconstruct the surface of a small transient snow impact from finite kernels.

use crate::rainline::{
    Mesh, Vertex, View, contact_trail::drive::base_height, graphics::Graphics,
    seasonal_play::RainlineSeason,
};
use bevy_math::{UVec3, Vec2, Vec3, Vec4};
use foreplay_physics::xtricky_snow::aggregate::{SnowImpact, SnowImpactParticle};
use std::{error::Error, path::Path, time::Instant};

pub(super) const SURFACE: u32 = 73;
const ISO_DENSITY: f32 = 0.34;
const KERNEL_RADIUS_SCALE: f32 = 2.28;
const TARGET_PITCH_M: f32 = 0.028;
const MAX_NODES: usize = 245_000;

pub(super) fn capture(
    graphics: &mut Graphics,
    season: &RainlineSeason,
    output: &Path,
    time: f32,
) -> Result<serde_json::Value, Box<dyn Error>> {
    let approach = &crate::rainline::foot_surface::zones()?[0];
    let anchor = approach.point(2.25, 0.32);
    let bed = base_height(anchor);
    let translation = Vec3::new(anchor.x, bed, anchor.y);
    let native_surface_height = |local| {
        let point = anchor + local;
        let depth = season
            .sample(point)
            .map_or(0.0, |snow| snow.snow_depth_m + snow.crust_depth_m);
        base_height(point) + depth - bed
    };
    // Pre-sample the same support used by the snow-covered terrace. Collision
    // reads remain continuous across a cooked terrain-cell boundary.
    let support = ImpactSupport::new(native_surface_height);
    let local_min = [-ImpactSupport::HALF_M; 2];
    let fixture = serde_json::json!({
        "coordinate_convention": "X/Z plane, upward Y, row-major Z then X",
        "world_anchor_xyz_m": translation.to_array(),
        "local_grid_min_xz_m": local_min,
        "side": ImpactSupport::SIDE,
        "spacing_m": ImpactSupport::PITCH_M,
        "height_m": support.heights,
    });
    std::fs::write(
        output.join("impact-terrain.json"),
        serde_json::to_vec(&fixture)?,
    )?;
    let ground = |point| support.height(point);
    let view = View {
        eye: translation + Vec3::new(2.9, 1.47, 1.78),
        target: translation + Vec3::new(0.0, 1.01, 0.10),
        fov: 46.0,
    };
    let mut slab = SnowImpact::demo();
    let mut frames = Vec::new();
    const CAPTURE_TICKS: usize = 540;
    let mut steps_us = 0_u128;
    let mut impact = None;
    for tick in 1..=CAPTURE_TICKS {
        let start = Instant::now();
        slab.step_on(1.0 / 120.0, ground);
        steps_us += start.elapsed().as_micros();
        let state = slab.receipt();
        let first_hit = impact.is_none() && state.first_impact_s.is_some();
        if first_hit {
            impact = Some(tick);
        }
        let capture = if tick == 48 {
            Some("snow-impact-airborne.png")
        } else if first_hit {
            Some("snow-impact-contact.png")
        } else if impact.is_some_and(|first| tick == first + 17) {
            Some("snow-impact-fragments.png")
        } else if tick == CAPTURE_TICKS {
            Some("snow-impact-settled.png")
        } else {
            None
        };
        if let Some(name) = capture {
            let mesh_start = Instant::now();
            let mesh = surface(slab.particles(), translation);
            let reconstruction_us = mesh_start.elapsed().as_micros() as u64;
            mesh.validate()?;
            graphics.set_snow_impact(&mesh);
            graphics.capture(view, time)?.save(output.join(name))?;
            frames.push(serde_json::json!({
                "file": name,
                "seconds": state.elapsed_s,
                "triangles": mesh.indices.len() / 3,
                "reconstruction_cpu_us": reconstruction_us,
                "broken_bonds": state.broken_bonds,
                "connected_fragments": state.fragment_count,
                "airborne_kg": state.airborne_mass_kg,
                "settled_kg": state.settled_mass_kg,
                "horizontal_span_m": state.horizontal_span_m,
            }));
        }
    }
    graphics.set_snow_impact(&Mesh::default());
    let state = slab.receipt();
    if frames.len() != 4
        || state.broken_bonds == 0
        || state.settled_mass_kg <= 0.0
        || (state.total_mass_kg - state.initial_mass_kg).abs() > 1.0e-6
    {
        return Err(
            format!("Snow slab did not break and settle with conserved mass: {state:?}").into(),
        );
    }
    Ok(serde_json::json!({
        "particle_count": slab.particles().len(),
        "collision_fixture": "impact-terrain.json",
        "mass_kg": state.total_mass_kg,
        "mass_residual_kg": state.total_mass_kg - state.initial_mass_kg,
        "initial_bonds": state.initial_bonds,
        "broken_bonds": state.broken_bonds,
        "connected_fragments": state.fragment_count,
        "largest_fragment_particles": state.largest_fragment_particles,
        "first_impact_s": state.first_impact_s,
        "peak_impact_speed_mps": state.peak_impact_speed_mps,
        "settled_kg": state.settled_mass_kg,
        "simulation_mean_cpu_us_per_120hz_tick": steps_us as f64 / CAPTURE_TICKS as f64,
        "frames": frames,
    }))
}

struct ImpactSupport {
    heights: Vec<f32>,
}

impl ImpactSupport {
    const SIDE: usize = 81;
    const HALF_M: f32 = 3.2;
    const PITCH_M: f32 = 2.0 * Self::HALF_M / (Self::SIDE as f32 - 1.0);

    fn new(sample: impl Fn(Vec2) -> f32) -> Self {
        let mut heights = Vec::with_capacity(Self::SIDE * Self::SIDE);
        for z in 0..Self::SIDE {
            for x in 0..Self::SIDE {
                let p = Vec2::new(x as f32, z as f32) * Self::PITCH_M - Self::HALF_M;
                heights.push(sample(p));
            }
        }
        Self { heights }
    }

    fn height(&self, p: Vec2) -> f32 {
        let grid = ((p + Self::HALF_M) / Self::PITCH_M)
            .clamp(Vec2::ZERO, Vec2::splat(Self::SIDE as f32 - 1.0));
        let cell = grid
            .as_uvec2()
            .min(bevy_math::UVec2::splat(Self::SIDE as u32 - 2));
        let fraction = grid - cell.as_vec2();
        let i = cell.y as usize * Self::SIDE + cell.x as usize;
        let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t;
        let near = lerp(self.heights[i], self.heights[i + 1], fraction.x);
        let far = lerp(
            self.heights[i + Self::SIDE],
            self.heights[i + Self::SIDE + 1],
            fraction.x,
        );
        lerp(near, far, fraction.y)
    }
}

/// Render reconstruction uses particles' signed density gradient for coherent
/// normals. The particles themselves retain the physical mass.
pub(super) fn surface(particles: &[SnowImpactParticle], translation: Vec3) -> Mesh {
    if particles.is_empty() {
        return Mesh::default();
    }
    let (min, max) = particles.iter().fold(
        (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
        |(min, max), particle| {
            let radius = KERNEL_RADIUS_SCALE * particle.radius_m + TARGET_PITCH_M;
            (
                min.min(particle.position - radius),
                max.max(particle.position + radius),
            )
        },
    );
    let mut pitch = TARGET_PITCH_M;
    let (origin, size) = loop {
        let origin = (min / pitch).floor() * pitch;
        let size = ((max - origin) / pitch).ceil().as_uvec3() + UVec3::ONE;
        if size.x as usize * size.y as usize * size.z as usize <= MAX_NODES {
            break (origin, size);
        }
        pitch *= 1.3;
    };
    let index = |p: UVec3| ((p.z * size.y + p.y) * size.x + p.x) as usize;
    let world = |p: UVec3| origin + p.as_vec3() * pitch;
    let mut field = vec![Vec4::ZERO; index(size - UVec3::ONE) + 1];
    for particle in particles {
        let support = KERNEL_RADIUS_SCALE * particle.radius_m;
        let center = particle.position;
        let first = (((center - support - origin) / pitch)
            .floor()
            .max(Vec3::ZERO))
        .as_uvec3();
        let last = ((center + support - origin) / pitch)
            .ceil()
            .as_uvec3()
            .min(size - UVec3::ONE);
        // Subtract the density at the finite support so adjacent kernels
        // approach zero continuously. Pitch is independent of kernel radii.
        let inverse_r2 = support.powi(-2);
        let edge = (-3.8_f32).exp();
        for z in first.z..=last.z {
            for y in first.y..=last.y {
                for x in first.x..=last.x {
                    let node = UVec3::new(x, y, z);
                    let offset = world(node) - center;
                    let r2 = offset.length_squared() * inverse_r2;
                    if r2 < 1.0 {
                        let weight = (-3.8 * r2).exp();
                        let outward = offset * (7.6 * inverse_r2 * weight);
                        field[index(node)] += outward.extend(weight - edge);
                    }
                }
            }
        }
    }
    let corners = std::array::from_fn::<_, 8, _>(|i| {
        UVec3::new((i & 1) as u32, ((i >> 1) & 1) as u32, ((i >> 2) & 1) as u32)
    });
    let tets = [
        [0, 1, 3, 7],
        [0, 3, 2, 7],
        [0, 2, 6, 7],
        [0, 6, 4, 7],
        [0, 4, 5, 7],
        [0, 5, 1, 7],
    ];
    let mut mesh = Mesh::default();
    for z in 0..size.z - 1 {
        for y in 0..size.y - 1 {
            for x in 0..size.x - 1 {
                let nodes = corners.map(|p| p + UVec3::new(x, y, z));
                let values = nodes.map(|node| field[index(node)]);
                let inside = values.map(|value| value.w >= ISO_DENSITY);
                if !inside.iter().any(|&value| value) || inside.iter().all(|&value| value) {
                    continue;
                }
                let positions = nodes.map(|node| world(node) + translation);
                for tetra in tets {
                    let (mut dense, mut air) = ([0; 4], [0; 4]);
                    let (mut dense_count, mut air_count) = (0, 0);
                    for sample in tetra {
                        if inside[sample] {
                            dense[dense_count] = sample;
                            dense_count += 1;
                        } else {
                            air[air_count] = sample;
                            air_count += 1;
                        }
                    }
                    let point_on = |a: usize, b: usize| {
                        let t = (ISO_DENSITY - values[a].w) / (values[b].w - values[a].w);
                        let p = positions[a].lerp(positions[b], t);
                        let normal = values[a]
                            .truncate()
                            .lerp(values[b].truncate(), t)
                            .normalize_or(Vec3::Y);
                        Vertex::new(p, normal, [0.36, 0.11, 0.0], SURFACE)
                    };
                    match dense_count {
                        1 => push_triangle(
                            &mut mesh,
                            std::array::from_fn(|i| point_on(dense[0], air[i])),
                        ),
                        2 => {
                            let [a, b, c, d] = [
                                point_on(dense[0], air[0]),
                                point_on(dense[0], air[1]),
                                point_on(dense[1], air[1]),
                                point_on(dense[1], air[0]),
                            ];
                            push_triangle(&mut mesh, [a, b, c]);
                            push_triangle(&mut mesh, [a, c, d]);
                        }
                        3 => push_triangle(
                            &mut mesh,
                            std::array::from_fn(|i| point_on(air[0], dense[i])),
                        ),
                        _ => {}
                    }
                }
            }
        }
    }
    mesh
}

fn push_triangle(mesh: &mut Mesh, mut corners: [Vertex; 3]) {
    let [a, b, c] = corners.map(|v| Vec3::from_array(v.position));
    let axis = (b - a).cross(c - a);
    if axis.length_squared() < 1.0e-16 {
        return;
    }
    let normal: Vec3 = corners.iter().map(|v| Vec3::from_array(v.normal)).sum();
    if axis.dot(normal) < 0.0 {
        corners.swap(1, 2);
    }
    let start = mesh.vertices.len() as u32;
    mesh.vertices.extend(corners);
    mesh.indices.extend([start, start + 1, start + 2]);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn impact_field_surface_has_finite_outward_geometry() {
        let particle = SnowImpactParticle {
            position: Vec3::ZERO,
            velocity: Vec3::ZERO,
            mass_kg: 0.34,
            radius_m: 0.09,
        };
        let mesh = surface(&[particle], Vec3::ZERO);
        assert!(mesh.indices.len() > 300 && mesh.validate().is_ok());
        assert!(mesh.vertices.iter().all(|vertex| {
            let n = Vec3::from_array(vertex.normal);
            n.dot(Vec3::from_array(vertex.position)) > 0.0 && n.is_normalized()
        }));
    }
}
