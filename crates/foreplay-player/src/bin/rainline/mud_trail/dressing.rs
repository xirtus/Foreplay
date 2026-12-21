// SPDX-License-Identifier: MPL-2.0

use std::f32::consts::TAU;

use bevy_math::{Quat, Vec2, Vec3};
use foreplay_core::{rock_forge::WeatheredRock, seed_tree_pcg::SeedTreeRng};
use foreplay_terrain::roads::surface_state::RoadWearReceipt;

use super::{Mesh, ROCK, SEED, SPLAT, Site, Vertex, WHEEL_OFFSET, at_height, normal, xz_at};

mod hillside;

pub(super) struct Deposit {
    center: Vec2,
    along: Vec2,
    radius: Vec2,
    response: [f32; 3],
}

impl Deposit {
    pub(super) fn airborne(splat: super::super::mud_spray::GroundSplat) -> Self {
        Self {
            center: splat.point,
            along: splat.direction,
            radius: splat.radius_m * Vec2::new(1.55, 0.83),
            response: [0.97, splat.density, 0.96],
        }
    }
}

pub(super) fn deposits(
    p: Vec2,
    tangent: Vec2,
    outward: f32,
    wetness: f32,
    wear: RoadWearReceipt,
    rng: &mut SeedTreeRng,
) -> Vec<Deposit> {
    if wetness < 0.35 || wear.moved_sediment_m3 <= 0.0 || !rng.chance(0.29 * wetness) {
        return Vec::new();
    }
    let sediment = (wear.moved_sediment_m3 * 720.0).min(1.0) as f32;
    spray(p, tangent, outward, wetness, sediment, 1.0, rng)
}

pub(super) fn spray(
    p: Vec2,
    tangent: Vec2,
    outward: f32,
    wetness: f32,
    sediment: f32,
    energy: f32,
    rng: &mut SeedTreeRng,
) -> Vec<Deposit> {
    (0..rng.range_u32(2, 6))
        .map(|i| {
            let lateral = normal(tangent) * outward;
            let radius = if i == 0 {
                0.108
            } else {
                rng.range_f32(0.023, 0.071)
            };
            let spray = (lateral * rng.range_f32(0.4, 1.0) - tangent * rng.range_f32(0.19, 0.65))
                .normalize();
            let throw =
                rng.range_f32(0.14, 0.61) * (0.72 + 0.28 * wetness) * (0.55 + 0.45 * energy);
            Deposit {
                center: p + spray * throw,
                along: spray,
                radius: Vec2::new(
                    radius * rng.range_f32(1.0, 1.69),
                    radius * rng.range_f32(0.46, 0.76),
                ),
                response: [
                    wetness,
                    sediment,
                    ((0.36 + sediment) * rng.range_f32(0.56, 1.0) * energy).min(1.0),
                ],
            }
        })
        .collect()
}

pub(super) fn deposit_mesh(site: &Site, mesh: &mut Mesh, deposits: &[Deposit]) {
    for stain in deposits {
        // Drape a small grid over the actual worn support so deposits do not
        // float over deep rut cuts. The renderer supplies a Gaussian falloff.
        let base = mesh.vertices.len() as u32;
        let across = normal(stain.along);
        for z in 0..3 {
            for x in 0..3 {
                let uv = Vec2::new(x as f32 - 1.0, z as f32 - 1.0);
                let p = stain.center
                    + stain.along * uv.x * stain.radius.x
                    + across * uv.y * stain.radius.y;
                let y = site
                    .road
                    .sample_height(p)
                    .unwrap_or_else(|| super::local_terrain(p));
                mesh.vertices.push(
                    Vertex::new(
                        at_height(p, y + 0.005),
                        site.normal(p),
                        stain.response,
                        SPLAT,
                    )
                    .with_uv(uv.x, uv.y),
                );
            }
        }
        for j in 0..2 {
            for i in 0..2 {
                let a = base + j * 3 + i;
                mesh.indices
                    .extend_from_slice(&[a, a + 3, a + 1, a + 3, a + 4, a + 1]);
            }
        }
    }
}

fn triangle(mesh: &mut Mesh, points: [Vec3; 3], tint: Vec3, surface: u32) {
    let n = (points[1] - points[0])
        .cross(points[2] - points[0])
        .normalize_or(Vec3::Y);
    let base = mesh.vertices.len() as u32;
    mesh.vertices
        .extend(points.map(|p| Vertex::new(p, n, tint.to_array(), surface)));
    mesh.indices.extend_from_slice(&[base, base + 1, base + 2]);
}

fn chip(mesh: &mut Mesh, p: Vec3, size: f32, dark: f32, rng: &mut SeedTreeRng) {
    let angles = TAU / 6.0;
    let spin = rng.range_f32(0.0, TAU);
    let q = Quat::from_rotation_y(spin);
    let l = rng.range_f32(1.0, 1.65);
    let w = rng.range_f32(0.48, 0.97);
    let rise = rng.range_f32(0.29, 0.55) * size;
    let tint = Vec3::new(0.111, 0.092, 0.071).lerp(Vec3::new(0.051, 0.058, 0.050), dark * 0.57)
        * rng.range_f32(0.57, 1.61);
    let corners = std::array::from_fn::<_, 6, _>(|i| {
        let angle = i as f32 * angles + rng.range_f32(-0.26, 0.26);
        let r = size * rng.range_f32(0.66, 1.16);
        q * Vec3::new(
            angle.cos() * r * l,
            rng.range_f32(-0.24, -0.10) * size,
            angle.sin() * r * w,
        ) + p
    });
    let cap = std::array::from_fn::<_, 6, _>(|i| {
        p + (corners[i] - p) * rng.range_f32(0.52, 0.86)
            + q * Vec3::new(0.16 * size, rise * rng.range_f32(0.62, 1.31), -0.14 * size)
    });
    for i in 0..6 {
        let j = (i + 1) % 6;
        triangle(
            mesh,
            [corners[i], cap[i], corners[j]],
            tint * rng.range_f32(0.73, 0.94),
            ROCK,
        );
        triangle(
            mesh,
            [corners[j], cap[i], cap[j]],
            tint * rng.range_f32(0.77, 0.98),
            ROCK,
        );
    }
    for i in 1..5 {
        triangle(
            mesh,
            [cap[0], cap[i + 1], cap[i]],
            tint * rng.range_f32(0.92, 1.11),
            ROCK,
        );
    }
}

fn bound_rock(
    site: &Site,
    mesh: &mut Mesh,
    root: Vec3,
    extent: Vec3,
    moss: f32,
    rng: &mut SeedTreeRng,
) {
    let rock = WeatheredRock {
        seed: u64::from(rng.range_u32(1, u32::MAX)),
        radius: 1.0,
        height: 1.0,
        subdivisions: 4,
        pin_front: false,
    }
    .build();
    let Ok(rock) = rock else { return };
    let slope = site.normal(Vec2::new(root.x, root.z));
    let rotation = Quat::from_rotation_arc(Vec3::Y, slope)
        * Quat::from_rotation_y(rng.range_f32(-0.52, 0.52))
        * Quat::from_rotation_z(rng.range_f32(-0.14, 0.18));
    let transformed: Vec<_> = rock
        .vertices
        .iter()
        .map(|v| root + rotation * (v.position * extent))
        .collect();
    // Fit the lower perimeter to the sampled grade instead of suspending the
    // downhill half of a tilted block over a curved section of bank.
    let recess = rock
        .vertices
        .iter()
        .zip(&transformed)
        .filter(|(v, _)| v.position.y < -0.04)
        .map(|(_, &p)| {
            let h = site
                .road
                .sample_height(Vec2::new(p.x, p.z))
                .unwrap_or_else(|| super::ground::terrain_height(p.x, p.z));
            p.y - h
        })
        .fold(0.0_f32, f32::max)
        + 0.028;
    let gray = Vec3::new(0.104, 0.091, 0.071) * rng.range_f32(0.82, 1.17);
    let lichen = Vec3::new(0.049, 0.075, 0.031);
    for tri in rock.indices.chunks_exact(3) {
        let indices = [tri[0], tri[1], tri[2]].map(|i| i as usize);
        let points = indices.map(|i| transformed[i] - Vec3::Y * recess);
        let face = (points[1] - points[0])
            .cross(points[2] - points[0])
            .normalize_or(slope);
        let base = mesh.vertices.len() as u32;
        for (point, i) in points.into_iter().zip(indices) {
            let v = &rock.vertices[i];
            // Retain fractured faces with softer shading across the weathered edges.
            let smooth = (rotation * (v.normal / extent)).normalize_or(face);
            let n = face.lerp(smooth, 0.57).normalize_or(face);
            let joints = 0.80 + 0.20 * (v.position.y * 13.7 + v.position.z * 2.8).sin().abs();
            let color = gray.lerp(
                lichen,
                (moss * n.y.max(0.0) * (0.34 + v.deposition)).clamp(0.0, 0.75),
            ) * (0.75 + 0.47 * v.mineral)
                * joints;
            mesh.vertices
                .push(Vertex::new(point, n, color.to_array(), ROCK));
        }
        mesh.indices.extend_from_slice(&[base, base + 1, base + 2]);
    }
}

fn fern(mesh: &mut Mesh, p: Vec3, size: f32, rng: &mut SeedTreeRng) {
    let phase = rng.range_f32(0.0, TAU);
    for index in 0..5 {
        let angle = index as f32 * TAU / 5.0 + phase + rng.range_f32(-0.23, 0.23);
        let axis = Vec3::new(angle.cos(), 0.0, angle.sin());
        let tangent = Vec3::new(-angle.sin(), 0.0, angle.cos());
        let length = size * rng.range_f32(0.81, 1.20);
        let arc = |t: f32| {
            p + axis * (t * length) + Vec3::Y * (length * (0.32 * t + (t * 2.01).sin() * 0.44))
        };
        for i in 1..9 {
            let t = i as f32 / 10.0;
            let a = arc(t);
            let width = length * (1.0 - t).powf(0.71) * 0.32;
            let leaf_length = length * (0.13 - t * 0.075);
            for sign in [-1.0, 1.0] {
                let tip =
                    a + tangent * (sign * width) + axis * leaf_length - Vec3::Y * width * 0.28;
                let center = a.lerp(tip, 0.59) + Vec3::Y * 0.009;
                let stem_a = a - axis * leaf_length * 0.34;
                let stem_b = a + axis * leaf_length * 0.46;
                let color = Vec3::new(0.089, 0.170, 0.039) * rng.range_f32(0.58, 1.38);
                triangle(mesh, [stem_a, center, tip], color * 0.78, 4);
                triangle(mesh, [stem_a, stem_b, center], color, 4);
                triangle(mesh, [stem_b, tip, center], color * 1.02, 4);
            }
        }
    }
}

pub(super) fn rocks(site: &Site, mesh: &mut Mesh) {
    let line = &site.road.centerlines[0];
    let mut rng = SeedTreeRng::from_seed(SEED ^ 0x2291_7bfd);
    for i in 0..3550 {
        let station = rng.range_f32(0.38, line.total_length - 0.45);
        let sign = if rng.chance(0.5) { -1.0 } else { 1.0 };
        let offset = if i < 2500 {
            sign * (1.30 + rng.next_f32().powf(1.6) * 1.42 + 0.12 * (station * 1.1 + sign).sin())
        } else {
            rng.range_f32(-1.62, 1.62)
        };
        let in_wheel = (offset.abs() - WHEEL_OFFSET).abs() < 0.25;
        if in_wheel && rng.chance(0.79) {
            continue;
        }
        let Some(p) = site.position(station, offset) else {
            continue;
        };
        let xz = Vec2::new(p.x, p.z);
        if site
            .pools
            .iter()
            .any(|pool| pool.depth_at(xz).unwrap_or(0.0) > 0.022)
            && rng.chance(0.92)
        {
            continue;
        }
        let rocky_band =
            1.0 + 0.47 * (offset.abs() - 1.26).clamp(0.0, 0.64) * (station * 1.75).cos().abs();
        let size = rng.range_f32(0.015, 0.132)
            * (0.5 + offset.abs() * 0.32)
            * rng.next_f32().powf(1.24).max(0.20)
            * rocky_band;
        let wetness = site.state.wetness_at(xz);
        chip(mesh, p, size, wetness, &mut rng);
    }
    // Two intermittent exposed stony banks. Wider rocks are seated into the
    // cut edge while their flakes taper toward the active wheel channels.
    for side in [-1.0_f32, 1.0] {
        for index in 0..28 {
            let station = 1.0 + index as f32 / 28.0 * (line.total_length - 1.5);
            let s = station + rng.range_f32(-0.43, 0.43);
            let patch = (station * 0.62 + side).sin();
            let d = side * rng.range_f32(1.79, 3.13);
            let Some(p) = site.position(s, d) else {
                continue;
            };
            if patch > -0.15 || rng.chance(0.24) {
                let size = rng.range_f32(0.14, 0.40) + 0.11 * patch.max(0.0);
                bound_rock(
                    site,
                    mesh,
                    p,
                    Vec3::new(1.18, 0.56, 1.07) * size,
                    rng.range_f32(0.31, 0.84),
                    &mut rng,
                );
            }
            if d.abs() > 2.23 && (patch < 0.61 || rng.chance(0.32)) {
                let some_fern = s + rng.range_f32(0.15, 0.64);
                let side_fern = d + side * rng.range_f32(0.13, 0.47);
                if let Some((p, _)) = xz_at(line, some_fern, side_fern)
                    && let Some(y) = site.road.sample_height(p)
                {
                    fern(mesh, at_height(p, y), rng.range_f32(0.24, 0.57), &mut rng);
                }
            }
        }
    }
    cut_bank_strata(site, mesh);
    hillside::dress(site, mesh);
}

fn cut_bank_strata(site: &Site, mesh: &mut Mesh) {
    let mut rng = SeedTreeRng::from_seed(SEED ^ 0xa193_f87b);
    // Broken bedding follows the longitudinal uphill cut. Soil and ferns fill
    // the intervals between wider stone exposures, rather than lining the verge.
    for (station, offset) in [
        (12.6, -5.05),
        (14.8, -3.38),
        (16.2, -6.4),
        (17.9, -4.24),
        (20.45, -3.68),
        (21.1, -6.0),
        (22.7, -4.66),
        (24.7, -3.84),
        (25.0, -6.8),
        (27.05, -4.38),
        (29.1, -6.3),
        (31.2, -4.45),
        (33.0, -5.8),
    ] {
        for i in 0..6 {
            let s = station + (i as f32 - 2.5) * 0.32 + rng.range_f32(-0.14, 0.13);
            let d = offset + (i as f32 - 2.5) * 0.078 + rng.range_f32(-0.14, 0.15);
            let Some(root) = site.position(s, d) else {
                continue;
            };
            let extent = Vec3::new(
                rng.range_f32(0.23, 0.55),
                rng.range_f32(0.12, 0.31),
                rng.range_f32(0.32, 0.85),
            );
            bound_rock(
                site,
                mesh,
                root,
                extent,
                rng.range_f32(0.32, 0.83),
                &mut rng,
            );
        }
        for _ in 0..5 {
            let s = station + rng.range_f32(-1.28, 1.20);
            let d = offset + rng.range_f32(-0.51, 0.61);
            if let Some(root) = site.position(s, d) {
                fern(
                    mesh,
                    root - Vec3::Y * 0.010,
                    rng.range_f32(0.26, 0.50),
                    &mut rng,
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mud_trail_cut_bank_rock_is_both_visible_and_embedded() {
        let site = super::super::SITE.as_ref().expect("cooked terrace");
        let mut mesh = Mesh::default();
        let mut rng = SeedTreeRng::from_seed(61984);
        let root = site.position(22.7, -4.66).expect("uphill cut");
        bound_rock(
            site,
            &mut mesh,
            root,
            Vec3::new(0.24, 0.19, 0.44),
            0.58,
            &mut rng,
        );
        mesh.validate().expect("coherent RockForge bedding");
        let clearance = mesh.vertices.iter().map(|v| {
            let [x, y, z] = v.position;
            y - site
                .road
                .sample_height(Vec2::new(x, z))
                .expect("native bed under rock")
        });
        let [min, max] = clearance.fold([f32::INFINITY, f32::NEG_INFINITY], |[min, max], value| {
            [min.min(value), max.max(value)]
        });
        assert!(
            min < -0.02 && max > 0.03,
            "buried to {min}, exposed to {max}"
        );
    }
}
