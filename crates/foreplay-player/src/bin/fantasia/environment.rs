// SPDX-License-Identifier: MPL-2.0
//! The first Boughward route. Traversable surfaces take their dimensions from
//! the course; furnished walls, porch rails, and furniture emit matching contact.

mod geometry;
mod treehouse;

use super::Vertex;
use super::traversal::{Course, Solid};
use bevy_math::Vec3;
use foreplay_flora::{
    rng::Rng,
    wave_woody::{WaveWoodyLod, WaveWoodyPose, WaveWoodySpecies, grow_woody},
};
use geometry::{Mesh, rgb};
use std::f32::consts::{PI, TAU};

const BARK: Vec3 = rgb(0.29, 0.124, 0.064);
const LEAF: Vec3 = rgb(0.078, 0.23, 0.088);
const VINE: Vec3 = rgb(0.17, 0.34, 0.105);
const GOLD: Vec3 = rgb(1.85, 1.05, 0.32);
const VALLEY_DROP: f32 = 23.0;

pub(super) fn build(course: &mut Course) -> Vec<Vertex> {
    let mut mesh = Mesh(Vec::with_capacity(780_000));
    let mut solids = Vec::new();
    let mut platforms = Vec::new();
    let mut rng = Rng::new(0x0042_4f55_4748_5741);
    forest(&mut mesh, course, &mut rng);
    distant_village(&mut mesh, course.origin);
    branch(&mut mesh, course);
    windway(&mut mesh, course);
    rideable_vine(&mut mesh, course, &mut rng);
    for (id, house) in course.houses.iter().enumerate() {
        treehouse::build(&mut mesh, &mut solids, house, id);
        let at = house.center + Vec3::Z * house.door_side * (house.half_depth - 0.084);
        let half = Vec3::new(house.door_half_width + 0.24, 0.078, 0.212);
        let bark = mesh.0.len();
        // Recess the visible join under the indoor floor and hewn porch.
        // The support top remains flush across all three surfaces.
        mesh.cuboid(
            at - Vec3::Y * (half.y + 0.025),
            half,
            rgb(0.29, 0.163, 0.077),
        );
        mesh.set_material(bark, 3);
        platforms.push(Solid {
            min: at - half - Vec3::Y * half.y,
            max: at + half - Vec3::Y * half.y,
        });
        wrap_deck(&mut mesh, &mut solids, &mut platforms, house, id);
    }
    treehouse::balcony(&mut mesh, &mut solids, &mut platforms, &course.houses[1]);
    append_missing(&mut course.solids, solids);
    append_missing(&mut course.platforms, platforms);
    mesh.0
}

/// Resident silhouettes around the traversal district. These background homes
/// share the hut palette and forked foundations and have no gameplay surfaces.
fn distant_village(mesh: &mut Mesh, origin: Vec3) {
    let mut rng = Rng::new(0x4c41_4e54_4552_4e53);
    for (trunk, porch, radius) in [
        (
            Vec3::new(-21.0, 14.0, 36.0),
            Vec3::new(-8.9, 14.8, 34.0),
            2.81,
        ),
        (
            Vec3::new(22.0, 17.1, 38.0),
            Vec3::new(10.9, 18.4, 41.0),
            3.12,
        ),
        (
            Vec3::new(-21.0, 26.5, 36.0),
            Vec3::new(-14.8, 26.8, 47.1),
            2.08,
        ),
        (
            Vec3::new(20.0, 28.2, 65.0),
            Vec3::new(13.5, 31.0, 55.8),
            2.24,
        ),
        (
            Vec3::new(-18.0, 1.1, 59.0),
            Vec3::new(-10.5, 5.9, 51.8),
            2.03,
        ),
    ] {
        let root = origin + trunk;
        let center = origin + porch;
        let axis = (center - root).with_y(0.0).normalize_or(Vec3::X);
        let across = Vec3::Y.cross(axis);
        let joint = center - axis * radius * 0.62 - Vec3::Y * 0.58;
        let base = root.lerp(joint, 0.62) - Vec3::Y * 0.85;
        let tag = mesh.0.len();
        for side in [-1.0, 1.0] {
            let tip =
                center + across * (side * radius * 0.79) + axis * radius * 0.91 - Vec3::Y * 0.32;
            let part: [Vec3; 9] = std::array::from_fn(|i| {
                let t = i as f32 / 8.0;
                let hinge = base + across * side * 0.31;
                root.lerp(hinge, t).lerp(hinge.lerp(tip, t), t)
            });
            mesh.tube(&part, 9, |i, a| {
                let t = i as f32 / 8.0;
                bark_profile(radius * (0.41 * (1.0 - t).powf(1.10) + 0.045), a, t)
            });
        }
        let outer = radius * 1.28;
        let platform: [Vec3; 29] = std::array::from_fn(|i| {
            let angle = i as f32 * TAU / 28.0;
            let distortion = 1.0 + 0.045 * (angle * 3.0 + radius).sin();
            center + Vec3::new(angle.cos() * outer, 0.0, angle.sin() * outer) * distortion
        });
        for pair in platform.windows(2) {
            mesh.tri(center, pair[1], pair[0], BARK * 1.15);
            let di = Vec3::Y * 0.26;
            mesh.quad(pair[0], pair[1], pair[1] - di, pair[0] - di, BARK * 0.76);
        }
        mesh.set_material(tag, 3);

        let wall_y = radius * 0.78;
        let wall = rgb(0.30, 0.217, 0.13) * rng.range(0.82, 1.16);
        let bark_tag = mesh.0.len();
        mesh.tube(
            &[
                center,
                center + Vec3::Y * wall_y * 0.56,
                center + Vec3::Y * wall_y,
            ],
            24,
            |y, angle| {
                let delta = if y == 1 { 0.039 } else { 0.0 };
                (
                    radius * (1.0 + delta + 0.012 * (angle * 10.0).sin()),
                    wall * (0.89 + 0.12 * (angle * 8.0).sin()),
                )
            },
        );
        mesh.set_material(bark_tag, 1);
        for sector in 0..5 {
            let turn = sector as f32 * TAU / 5.0 + radius;
            let out = Vec3::new(turn.cos(), 0.0, turn.sin());
            let side = Vec3::Y.cross(out);
            let wall_center = center + out * (radius + 0.12) + Vec3::Y * wall_y * 0.56;
            let half = radius * 0.163;
            mesh.oriented_box(
                wall_center,
                [side * half * 1.16, Vec3::Y * half * 1.10, out * 0.080],
                BARK * 0.51,
            );
            mesh.oriented_box(
                wall_center + out * 0.081,
                [side * half, Vec3::Y * half * 0.91, out * 0.012],
                rgb(1.68, 1.07, 0.42) * rng.range(0.84, 1.03),
            );
            mesh.oriented_box(
                wall_center + out * 0.096,
                [side * 0.037, Vec3::Y * half, out * 0.012],
                BARK * 0.64,
            );
        }
        let canopy = rgb(0.148, 0.185, 0.086) * rng.range(0.89, 1.12);
        let roof = |a: f32, t: f32, lip: f32| {
            let r = radius
                * (1.22 * (1.0 - t).max(0.0).powf(0.83)
                    + 0.025 * (a * 14.0 + t * 23.0).sin() * (1.0 - t));
            center + Vec3::new(a.cos() * r, wall_y + t * radius * 0.60 + lip, a.sin() * r)
        };
        for row in 0..5 {
            let a = row as f32 / 5.0;
            let b = ((row as f32 + 1.20) / 5.0).min(1.0);
            for sector in 0..25 {
                let l = sector as f32 * TAU / 25.0;
                let r = (sector + 1) as f32 * TAU / 25.0;
                mesh.quad(
                    roof(l, a, 0.064),
                    roof(l, b, 0.0),
                    roof(r, b, 0.0),
                    roof(r, a, 0.064),
                    canopy * (0.89 + 0.13 * (sector as f32 * 2.09 + row as f32).sin()),
                );
            }
        }
        let guard: [Vec3; 23] = std::array::from_fn(|i| {
            let angle = i as f32 * TAU / 22.0;
            center
                + Vec3::new(
                    angle.cos() * outer * 0.99,
                    0.67 + 0.038 * (i as f32 * 1.34).sin(),
                    angle.sin() * outer * 0.99,
                )
        });
        let tag = mesh.0.len();
        mesh.tube(&guard, 5, |_, _| (0.071, BARK * 0.82));
        mesh.set_material(tag, 3);
        let ivy: [Vec3; 15] = std::array::from_fn(|i| {
            let u = i as f32 / 14.0;
            let angle = u * TAU;
            center
                + Vec3::new(
                    angle.cos() * outer,
                    0.42 - 0.19 * (u * TAU * 3.0).sin().abs(),
                    angle.sin() * outer,
                )
        });
        flowering_ivy(mesh, &ivy, 0.68, &mut rng);
    }
}

fn wrap_deck(
    mesh: &mut Mesh,
    solids: &mut Vec<Solid>,
    platforms: &mut Vec<Solid>,
    house: &super::traversal::House,
    id: usize,
) {
    let p = |a: f32, y: f32, offset: f32| {
        house.center
            + Vec3::new(
                (house.half_width + offset) * a.sin(),
                y,
                house.door_side * (house.half_depth + offset) * a.cos(),
            )
    };
    let mut rng = Rng::new(0x4445_434b + id as u64);
    let inner = -0.09;
    let outer = 1.31;
    for side in [-1.0_f32, 1.0] {
        for i in 0..25 {
            let a0 = side * (0.38 + i as f32 * 0.047);
            let a1 = a0 + side * 0.047;
            let mut corners = [
                p(a0, -0.009, inner),
                p(a0, -0.009, outer),
                p(a1, -0.009, outer),
                p(a1, -0.009, inner),
            ];
            if (corners[1] - corners[0]).cross(corners[2] - corners[0]).y < 0.0 {
                corners.reverse();
            }
            let bark = mesh.0.len();
            mesh.quad(
                corners[0],
                corners[1],
                corners[2],
                corners[3],
                rgb(0.28, 0.149, 0.078),
            );
            let margin = Vec3::new(0.013, 0.0, 0.013);
            let low = corners[0].min(corners[1]).min(corners[2]).min(corners[3]);
            let high = corners[0].max(corners[1]).max(corners[2]).max(corners[3]);
            platforms.push(Solid {
                min: low - Vec3::Y * 0.24 + margin,
                max: high - margin,
            });
            let shoulder = [
                (0.0, -0.009),
                (0.022, -0.052),
                (0.017, -0.137),
                (-0.043, -0.239),
            ];
            for strip in shoulder.windows(2) {
                let [(dx0, y0), (dx1, y1)] = [strip[0], strip[1]];
                let mut rim = [
                    p(a0, y0, outer + dx0),
                    p(a1, y0, outer + dx0),
                    p(a1, y1, outer + dx1),
                    p(a0, y1, outer + dx1),
                ];
                if side * house.door_side < 0.0 {
                    rim.reverse();
                }
                mesh.quad(
                    rim[0],
                    rim[1],
                    rim[2],
                    rim[3],
                    BARK * (0.67 + (0.92 + y0) * 0.16),
                );
            }
            mesh.set_material(bark, 3);
            if i % 5 == 0 {
                let low = p(a0, -0.01, outer);
                let high = p(a0 + side * 0.023, 1.05, outer - 0.05);
                let bark = mesh.0.len();
                mesh.tube(
                    &[low, low.lerp(high, 0.51) + Vec3::Y * 0.055, high],
                    8,
                    |i, _| ([0.084, 0.078, 0.065][i], BARK * 0.81),
                );
                mesh.set_material(bark, 1);
                let side_bound = Vec3::new(0.065, 0.0, 0.065);
                solids.push(Solid {
                    min: low.min(high) - side_bound,
                    max: low.max(high) + side_bound,
                });
            }
            let a = p(a0, 0.95, outer - 0.052);
            let b = p(a1, 0.95, outer - 0.052);
            solids.push(Solid {
                min: a.min(b) - Vec3::splat(0.051),
                max: a.max(b) + Vec3::splat(0.051),
            });
        }
        let rail: [Vec3; 51] = std::array::from_fn(|i| {
            let a = side * (0.38 + 1.175 * i as f32 / 50.0);
            p(a, 0.95 + 0.034 * (i as f32 * 0.17).cos(), outer - 0.052)
        });
        let bark = mesh.0.len();
        mesh.tube(&rail, 8, |_, _| (0.065, BARK * 0.81));
        mesh.set_material(bark, 3);
        let ivy: [Vec3; 51] = std::array::from_fn(|i| {
            let a = side * (0.38 + 1.175 * i as f32 / 50.0);
            p(
                a,
                0.67 - 0.30 * (i as f32 * 0.17).sin().abs(),
                outer + 0.016,
            )
        });
        flowering_ivy(mesh, &ivy, 0.80, &mut rng);
    }
}

fn append_missing(items: &mut Vec<Solid>, generated: Vec<Solid>) {
    for item in generated {
        if !items
            .iter()
            .any(|existing| item.min == existing.min && item.max == existing.max)
        {
            items.push(item);
        }
    }
}

fn branch(mesh: &mut Mesh, course: &Course) {
    let samples = course.branch_centers();
    let tangent = |t: f32| {
        (course.branch_center((t + 0.015).min(1.0)) - course.branch_center((t - 0.015).max(0.0)))
            .normalize_or(Vec3::Z)
    };
    let bark = mesh.0.len();
    mesh.tube(samples, 32, |i, angle| {
        let t = i as f32 / (samples.len() - 1) as f32;
        let ridge = 0.5 + 0.5 * (angle * 13.0 + t * 9.0).sin();
        let color = BARK * (0.82 + ridge * 0.45);
        (
            course.branch_radius,
            color.lerp(LEAF * 0.92, ridge.powi(13) * 0.48),
        )
    });
    mesh.set_material(bark, 3);
    branch_end_grain(mesh, course.branch_end, tangent(1.0), course.branch_radius);
    let anchor = course.branch_start + Vec3::new(-6.8, -5.2, -7.6);
    let bark = mesh.0.len();
    mesh.tube(
        &[
            anchor,
            anchor + Vec3::new(2.4, 1.8, 2.0),
            course.branch_start,
            course.branch_center(0.22),
        ],
        19,
        |i, angle| {
            let radius = [2.34, 2.12, 1.54, 0.87][i];
            bark_profile(radius, angle, i as f32 / 3.0)
        },
    );
    mesh.set_material(bark, 1);
    let mut rng = Rng::new(0x5049_4e4b_4956_59);
    for (side, joins) in [(-1.0, [0.10, 0.36, 0.71]), (1.0, [0.23, 0.54, 0.88])] {
        let twig_start = mesh.0.len();
        for (id, t) in joins.into_iter().enumerate() {
            let right = Vec3::Y.cross(tangent(t)).normalize_or(Vec3::X);
            let root = course.branch_center(t) + right * (side * course.branch_radius * 0.56)
                - Vec3::Y * 0.43;
            let knot = root + Vec3::new(side * (2.2 + id as f32 * 0.51), -0.23, 0.62);
            let fork = knot + Vec3::new(side * 2.3, 0.93, 1.04 - id as f32 * 1.3);
            let tip = fork + Vec3::new(side * 1.71, 0.86, 0.39);
            let curve: [Vec3; 15] = std::array::from_fn(|i| {
                let t = i as f32 / 14.0;
                root.lerp(knot, t)
                    .lerp(knot.lerp(fork, t), t)
                    .lerp(knot.lerp(fork, t).lerp(fork.lerp(tip, t), t), t)
            });
            let start = mesh.0.len();
            mesh.tube(&curve, 15, |row, angle| {
                let along = row as f32 / 14.0;
                bark_profile(
                    (0.57 + rng.range(0.0, 0.08)) * (1.0 - along).powf(1.22) + 0.057,
                    angle,
                    along,
                )
            });
            mesh.set_material(start, 3);
            crown_cluster(mesh, curve[10], curve[14], 1.3 + id as f32 * 0.42, &mut rng);
            let garland: [Vec3; 19] = std::array::from_fn(|i| {
                let v = i as f32 / 18.0;
                root.lerp(fork, v) + Vec3::Y * (-0.48 * (PI * v).sin() + 0.19)
            });
            flowering_ivy(mesh, &garland, 0.63, &mut rng);
        }
        debug_assert!(mesh.0.len() > twig_start);
        let trim: [Vec3; 53] = std::array::from_fn(|i| {
            let t = i as f32 / 52.0;
            let axis = tangent(t);
            let right = Vec3::Y.cross(axis).normalize_or(Vec3::X);
            let up = axis.cross(right).normalize_or(Vec3::Y);
            let scale = course.branch_radius / 1.6;
            course.branch_center(t)
                + right * (scale * side * (0.98 + 0.08 * (t * 14.0).sin()))
                + up * (scale * (1.26 + 0.07 * (t * 19.0).sin()))
        });
        flowering_ivy(mesh, &trim, 0.80, &mut rng);
    }
}

fn crown_cluster(mesh: &mut Mesh, base: Vec3, tip: Vec3, spread: f32, rng: &mut Rng) {
    let axis = (tip - base).normalize_or(Vec3::X);
    let side = axis.cross(Vec3::Y).normalize_or(Vec3::Z);
    for i in 0..19 {
        let u = (i as f32 + 0.5) / 19.0;
        let root = base.lerp(tip, u);
        let flip = if i % 2 == 0 { 1.0 } else { -1.0 };
        let reach = spread * rng.range(0.48, 1.23) * (1.0 - u * 0.40);
        let dir = side * flip + axis * 0.38;
        let end = root + dir * reach - Vec3::Y * reach * 0.18;
        mesh.link(root, end, 0.026, BARK * 0.61, 5);
        for leaflet in 0..8 {
            let bend = (leaflet as f32 + 1.0) / 9.0;
            let attach = root.lerp(end, bend);
            let aim = axis * if leaflet % 2 == 0 { 0.77 } else { -0.77 } + dir * 0.29;
            let leaf = attach + aim * reach * 0.64 + Vec3::Y * reach * rng.range(-0.13, 0.12);
            let shade = LEAF * rng.range(0.48, 1.59);
            mesh.leaf(attach, leaf, reach * rng.range(0.13, 0.23), shade);
        }
    }
}

fn flowering_ivy(mesh: &mut Mesh, points: &[Vec3], scale: f32, rng: &mut Rng) {
    mesh.tube(points, 7, |i, a| {
        let color = VINE * (0.73 + 0.18 * (a * 3.0 + i as f32 * 0.62).sin());
        (0.068 * scale, color)
    });
    for (i, &root) in points.iter().enumerate().step_by(2) {
        let near = points[i.saturating_sub(1)];
        let next = points[(i + 1).min(points.len() - 1)];
        let side = (next - near).cross(Vec3::Y).normalize_or(Vec3::X);
        let flip = if i % 4 == 0 { -1.0 } else { 1.0 };
        let length = rng.range(0.16, 0.57) * scale;
        let tip = root + side * (length * flip) - Vec3::Y * (length * 0.48);
        mesh.leaf(root, tip, length * 0.25, LEAF * rng.range(1.22, 1.95));
        if i % 6 <= 1 {
            let stem = root + side * (length * flip * 0.57) + Vec3::Y * (length * 0.38);
            mesh.link(root, stem, 0.014 * scale, VINE, 5);
            blossom(mesh, stem, scale * rng.range(0.10, 0.19));
        }
    }
}

fn blossom(mesh: &mut Mesh, at: Vec3, radius: f32) {
    let rose = rgb(0.58, 0.215, 0.30);
    for petal in 0..5 {
        let a = petal as f32 * TAU / 5.0;
        let radial = Vec3::new(a.cos(), 0.19 * a.sin(), a.sin());
        let across = Vec3::Y.cross(radial) * radius * 0.39;
        let start = at + radial * radius * 0.19;
        let middle = at + radial * radius * 0.68;
        let tip = at + radial * radius + Vec3::Y * radius * 0.15;
        let crown = middle + Vec3::Y * radius * 0.13;
        mesh.tri(start, crown, middle - across, rose * 0.79);
        mesh.tri(start, middle + across, crown, rose * 0.97);
        mesh.tri(middle - across, crown, tip, rose * 1.18);
        mesh.tri(crown, middle + across, tip, rose * 0.93);
    }
    mesh.cuboid(
        at + Vec3::Y * radius * 0.055,
        Vec3::splat(radius * 0.13),
        rgb(0.88, 0.62, 0.19),
    );
}

fn branch_end_grain(mesh: &mut Mesh, center: Vec3, normal: Vec3, radius: f32) {
    let across = normal.any_orthonormal_vector();
    let side = normal.cross(across);
    let radial = |angle: f32| across * angle.cos() + side * angle.sin();
    let end = center + normal * 0.003;
    for ring in 0..10 {
        let r0 = radius * (ring as f32 / 10.0).powf(1.13);
        let r1 = radius * ((ring + 1) as f32 / 10.0).powf(1.13);
        for segment in 0..32 {
            let dir0 = radial(TAU * segment as f32 / 32.0);
            let dir1 = radial(TAU * (segment + 1) as f32 / 32.0);
            let grain = (ring as f32 * 2.0 + segment as f32 * 0.39).sin() * 0.059;
            let color = if ring == 9 {
                BARK * 0.84
            } else {
                rgb(0.50, 0.29, 0.145) * (0.91 + grain)
            };
            mesh.quad(
                end + dir0 * r0,
                end + dir0 * r1,
                end + dir1 * r1,
                end + dir1 * r0,
                color,
            );
        }
    }
}

fn windway(mesh: &mut Mesh, course: &Course) {
    let gate = &course.windway;
    let normal = gate.normal.normalize_or(Vec3::Z);
    let right = Vec3::Y.cross(normal).normalize_or(Vec3::X);
    let up = normal.cross(right).normalize_or(Vec3::Y);
    let angle_point = |angle: f32| right * angle.cos() + up * angle.sin();
    for (radius, z, thickness, color) in [
        (gate.radius, 0.0, 0.067, GOLD),
        (gate.radius + 0.28, -0.08, 0.021, GOLD * 0.64),
        (gate.radius + 0.53, 0.31, 0.017, rgb(0.49, 0.80, 0.68)),
    ] {
        let ring: [Vec3; 97] = std::array::from_fn(|i| {
            gate.center + angle_point(TAU * i as f32 / 96.0) * radius + normal * z
        });
        mesh.tube(&ring, 5, |_, _| (thickness, color));
    }
    for j in 0..12 {
        let direction = angle_point(TAU * j as f32 / 12.0);
        let root = gate.center + direction * (gate.radius + 0.14);
        let fraction = if j % 3 == 0 { 0.89 } else { 0.51 };
        let apex = root + direction * fraction;
        let side = normal.cross(direction) * (fraction * 0.23);
        mesh.tri(root + side, apex, root - side, GOLD * 0.84);
        mesh.tri(root - side, apex + normal * 0.18, root + side, GOLD * 0.68);
    }
    for i in 0..7 {
        let sign = if i % 2 == 0 { -1.0 } else { 1.0 };
        let phase = i as f32 * 0.70;
        let offset = right * (gate.radius + 0.8) * sign + up * (phase.sin() * 2.55);
        let points: [Vec3; 18] = std::array::from_fn(|step| {
            let t = step as f32 / 17.0;
            gate.center
                + normal * (t * 13.0 - 7.0)
                + offset
                + up * ((t * 5.4 + phase).sin() * 0.31)
                + right * (t - 0.4) * sign * 1.2
        });
        mesh.tube(&points, 3, |step, _| {
            let taper = (step as f32 / 17.0 * std::f32::consts::PI).sin().max(0.12);
            (0.026 * taper, rgb(0.34, 0.66, 0.57) * (0.81 + taper * 0.26))
        });
    }
}

fn rideable_vine(mesh: &mut Mesh, course: &Course, rng: &mut Rng) {
    let points = course.rail.points();
    let radius = course.rail.radius;
    mesh.tube(points, 12, |row, angle| {
        let twist = (angle * 3.0 - row as f32 * 0.69).sin() * 0.5 + 0.5;
        (radius, VINE * (0.72 + twist * 0.58))
    });
    let mut previous = Vec3::ZERO;
    let mut wraps = [
        Vec::with_capacity(points.len()),
        Vec::with_capacity(points.len()),
    ];
    for (i, &point) in points.iter().enumerate() {
        let next = points[(i + 1).min(points.len() - 1)];
        let prior = points[i.saturating_sub(1)];
        let axis = (next - prior).normalize_or(Vec3::Z);
        previous =
            (previous - axis * previous.dot(axis)).normalize_or(axis.any_orthonormal_vector());
        let other = axis.cross(previous);
        for (strand, knots) in wraps.iter_mut().enumerate() {
            let angle = i as f32 * 0.49 + strand as f32 * TAU * 0.5;
            let direction = previous * angle.cos() + other * angle.sin();
            let base = point + direction * (radius + 0.006);
            knots.push(base);
            if (i + strand * 3) % 7 == 0 {
                let exit = base + direction * rng.range(0.24, 0.58) - Vec3::Y * 0.08;
                let leaf = exit - axis * rng.range(0.12, 0.27) + direction * 0.24;
                mesh.link(base, exit, 0.016, VINE * 0.79, 4);
                mesh.leaf(
                    exit,
                    leaf,
                    rng.range(0.098, 0.173),
                    LEAF * rng.range(1.35, 2.08),
                );
                if i % 3 == 0 {
                    mesh.leaf(
                        exit,
                        exit + other * 0.18 + Vec3::Y * 0.10,
                        0.08,
                        rgb(0.71, 0.28, 0.16),
                    );
                }
            }
        }
    }
    for knots in wraps {
        mesh.tube(&knots, 5, |step, _| {
            (0.039, VINE * (0.75 + 0.43 * (step as f32 * 0.38).sin()))
        });
    }
}

fn forest(mesh: &mut Mesh, course: &Course, rng: &mut Rng) {
    forest_floor(mesh, course.origin, rng);
    let lantern_offset = course.houses[1].center - course.origin;
    for (start, stop) in [
        (Vec3::new(-8.8, 23.2, -6.1), Vec3::new(-3.5, 25.0, 8.8)),
        (Vec3::new(14.0, 29.2, 11.1), Vec3::new(3.48, 26.6, 13.9)),
        (Vec3::new(-21.0, 30.9, 36.0), Vec3::new(-5.6, 28.38, 34.9)),
        (Vec3::new(22.0, 31.2, 38.0), Vec3::new(6.26, 28.1, 40.3)),
        (Vec3::new(-18.0, 21.8, 59.0), Vec3::new(-5.2, 22.9, 70.1)),
        (
            lantern_offset + Vec3::new(8.8, 6.6, 6.1),
            lantern_offset + Vec3::new(5.8, 8.3, -5.3),
        ),
    ] {
        let a = start + course.origin;
        let d = stop + course.origin;
        let b = a.lerp(d, 0.32) - Vec3::Y * 1.06;
        let c = a.lerp(d, 0.74) + Vec3::Y * 0.16;
        let frame: [Vec3; 19] = std::array::from_fn(|j| {
            let t = j as f32 / 18.0;
            a.lerp(b, t)
                .lerp(b.lerp(c, t), t)
                .lerp(b.lerp(c, t).lerp(c.lerp(d, t), t), t)
        });
        let from = mesh.0.len();
        mesh.tube(&frame, 19, |i, angle| {
            let t = i as f32 / 18.0;
            bark_profile(1.11 * (1.0 - t).powf(1.1) + 0.055, angle, t)
        });
        mesh.set_material(from, 1);
        crown_cluster(mesh, frame[6], frame[13], 1.65, rng);
        crown_cluster(mesh, frame[11], frame[18], 1.03, rng);
        let ivy: [Vec3; 33] = std::array::from_fn(|i| {
            let u = i as f32 / 32.0;
            a.lerp(c, u) - Vec3::Y * (0.30 + 1.95 * (PI * u).sin())
        });
        flowering_ivy(mesh, &ivy, 0.87, rng);
    }
    for (id, house) in course.houses.iter().enumerate() {
        let side = if id == 0 { -1.0 } else { 1.0 };
        let center = house.center;
        let base = Vec3::new(
            center.x + 8.8 * side,
            course.origin.y - 0.75 - VALLEY_DROP,
            center.z + 6.1 * side,
        );
        big_tree(
            mesh,
            base,
            57.0 + id as f32 * 11.0,
            4.7 + id as f32 * 0.31,
            rng,
        );
        for j in 0..3 {
            let x = (j as f32 - 1.0) * 3.2;
            let from = center + Vec3::new(x, -0.36, 1.2 * side);
            let into = base
                + Vec3::Y * (center.y - course.origin.y - 6.1 + VALLEY_DROP)
                + Vec3::new(1.5 * -side, 0.0, 0.6);
            let mid = (from + into) * 0.5 - Vec3::Y * 0.76;
            let bark = mesh.0.len();
            mesh.tube(&[into, mid, from], 9, |i, angle| {
                bark_profile([0.96, 0.69, 0.36][i], angle, i as f32 / 2.0)
            });
            mesh.set_material(bark, 1);
        }
    }

    // Wave A's real coast redwood recipe supplies the distant vertical rhythm.
    // Two seeded far-tier source meshes are reused with deterministic placement
    // and scalings. The foreground trees keep their authored route clearances.
    let specimens: [_; 2] = std::array::from_fn(|i| {
        grow_woody(
            WaveWoodySpecies::CoastRedwood,
            7104 + i as u64,
            WaveWoodyLod::Far,
            WaveWoodyPose::default(),
        )
    });
    for (i, (x, z)) in [
        (-18.0, -10.0),
        (22.0, -18.0),
        (14.0, 11.0),
        (-21.0, 36.0),
        (22.0, 38.0),
        (20.0, 65.0),
        (-18.0, 59.0),
        (-21.0, 105.0),
        (17.0, 112.0),
        (49.0, 71.0),
    ]
    .into_iter()
    .enumerate()
    {
        let size = Vec3::new(
            rng.range(1.0, 1.85),
            rng.range(1.40, 2.30),
            rng.range(1.0, 1.85),
        );
        let at = course.origin + Vec3::new(x, -0.58 - VALLEY_DROP, z);
        let tree = &specimens[i % 2];
        let tint = rng.range(0.80, 1.40);
        for &index in &tree.indices {
            let vertex = &tree.vertices[index as usize];
            let color = Vec3::from_array(vertex.color);
            let color = if color.y > color.x * 1.25 {
                color * 1.16 + rgb(0.018, 0.022, 0.007)
            } else {
                color * 1.16
            };
            mesh.vertex(
                at + Vec3::from_array(vertex.position) * size,
                (Vec3::from_array(vertex.normal) / size).normalize_or(Vec3::Y),
                color * tint,
            );
        }
    }
    // Three spare silhouettes disappear into layered mist below the district.
    // Their branch forks break the skyline for less than a thousand vertices.
    for (index, point) in [
        Vec3::new(41.0, 0.0, 26.0),
        Vec3::new(-39.0, 0.0, 79.0),
        Vec3::new(35.0, 0.0, 103.0),
    ]
    .into_iter()
    .enumerate()
    {
        let origin = course.origin + point - Vec3::Y * VALLEY_DROP;
        let tip = origin + Vec3::new(2.1, 82.0 + index as f32 * 4.8, 1.6);
        let middle = origin.lerp(tip, 0.51) - Vec3::X;
        mesh.tube(&[origin, middle, tip], 5, |i, _| {
            ([1.5, 0.65, 0.034][i], BARK * 0.63)
        });
        for (side, tier) in [(-1.0, 0.55), (1.0, 0.66), (-1.0, 0.75), (1.0, 0.84)] {
            let base = origin.lerp(tip, tier);
            let branch = base + Vec3::new(side * 4.4, 1.12, side * 3.7);
            mesh.link(base, branch, 0.12, BARK * 0.63, 4);
            for layer in 0..3 {
                let t = (layer as f32 + 1.0) / 3.0;
                let point = base.lerp(branch, t);
                mesh.leaf(
                    point,
                    point + Vec3::new(side * 1.3, 0.5, -2.4),
                    0.54,
                    LEAF * 0.53,
                );
            }
        }
    }
}

fn big_tree(mesh: &mut Mesh, root: Vec3, height: f32, radius: f32, rng: &mut Rng) {
    let full_height = height + VALLEY_DROP;
    let lean = Vec3::new(rng.range(-2.4, 2.4), 0.0, rng.range(-2.6, 2.6));
    let stem: [Vec3; 30] = std::array::from_fn(|row| {
        let t = row as f32 / 29.0;
        root + Vec3::Y * full_height * t + lean * t.powi(2)
    });
    let bark = mesh.0.len();
    mesh.tube(&stem, 38, |row, angle| {
        let t = row as f32 / 29.0;
        let r = radius * ((1.0 - t).powf(0.92) + 0.53 * (-t * 34.0).exp() + 0.020);
        bark_profile(r, angle, t)
    });
    mesh.set_material(bark, 1);
    for i in 0..9 {
        let angle = i as f32 * TAU / 9.0 + rng.range(-0.22, 0.22);
        let direction = Vec3::new(angle.cos(), 0.0, angle.sin());
        let length = rng.range(9.1, 17.4);
        let points: [Vec3; 8] = std::array::from_fn(|i| {
            let t = i as f32 / 7.0;
            root + direction * (radius * 0.56 + length * t)
                + Vec3::Y * (4.9 * (1.0 - t).powi(4) + 0.31 * (t * 10.0).sin())
        });
        let bark = mesh.0.len();
        mesh.tube(&points, 11, |row, angle| {
            let t = row as f32 / 7.0;
            bark_profile(radius * (0.57 * (1.0 - t).powf(1.72) + 0.028), angle, t)
        });
        mesh.set_material(bark, 1);
    }
    for tier in 0..14 {
        let t = 0.43 + tier as f32 * 0.036;
        let point = root + Vec3::Y * (VALLEY_DROP + height * t) + lean * t.powi(2);
        let angle = tier as f32 * 2.399_963 + rng.range(-0.31, 0.31);
        let outward = Vec3::new(angle.cos(), 0.0, angle.sin());
        let length = height * (1.0 - t).powf(0.73) * rng.range(0.28, 0.48);
        let curve =
            |u: f32| point + outward * (length * u) + Vec3::Y * length * (0.20 * u - 0.09 * u * u);
        let bough: [Vec3; 9] = std::array::from_fn(|i| curve(i as f32 / 8.0));
        let bark = mesh.0.len();
        mesh.tube(&bough, 13, |i, angle| {
            let u = i as f32 / 8.0;
            bark_profile(
                radius * (1.0 - t) * (0.48 * (1.0 - u).powf(1.21) + 0.018),
                angle,
                u,
            )
        });
        mesh.set_material(bark, 1);
        let lateral = Vec3::Y.cross(outward);
        for i in 0..13 {
            let u = 0.20 + 0.80 * i as f32 / 13.0;
            for sign in [-1.0, 1.0] {
                let base = curve(u);
                let dir = lateral * sign * 0.65 + outward * 0.55;
                let length = length * (0.46 - 0.24 * u) * rng.range(0.78, 1.22);
                let tip = base + dir * length + Vec3::Y * (length * 0.14);
                mesh.link(
                    base,
                    tip,
                    (length * 0.026).clamp(0.015, 0.12),
                    BARK * 0.78,
                    6,
                );
                let needles = if tier < 5 { 11 } else { 7 };
                for rank in 0..needles {
                    let v = 0.19 + rank as f32 * (0.76 / needles as f32);
                    let start = base.lerp(tip, v);
                    let flip = if rank % 2 == 0 { -1.0 } else { 1.0 };
                    let reach = length * (0.51 - v * 0.22);
                    let shoot = start + (outward * (flip * 0.69) + dir * 0.41) * reach
                        - Vec3::Y * length * v * 0.03;
                    let rgb = LEAF * rng.range(0.54, 1.6);
                    mesh.leaf(start, shoot, reach * 0.14, rgb);
                    if tier < 5 {
                        mesh.leaf(
                            start + Vec3::Y * 0.07,
                            shoot + Vec3::Y * reach * 0.12,
                            reach * 0.09,
                            rgb * 0.84,
                        );
                    }
                }
            }
        }
    }
}

fn bark_profile(radius: f32, angle: f32, t: f32) -> (f32, Vec3) {
    let channel = (angle * 17.0 + t * 15.0).sin();
    let buttress = (angle * 7.0 - t * 2.6).cos().powi(3);
    let r = radius * (1.0 + channel * 0.037 + buttress * 0.105 * (1.0 - 0.33 * t));
    let color =
        BARK * (0.89 + channel * 0.20 + buttress * 0.12 + (angle * 29.0 + t * 51.0).sin() * 0.10);
    (
        r,
        color.lerp(LEAF * 0.56, 0.29 * channel.max(0.0).powi(3) * (1.0 - t)),
    )
}

fn forest_floor(mesh: &mut Mesh, origin: Vec3, rng: &mut Rng) {
    let ground = |x: f32, z: f32| {
        let f =
            ((x * 0.121).sin() * (z * 0.083).cos() + (x * 0.063 + z * 0.11).sin() * 0.70) * 0.34;
        origin + Vec3::new(x, -0.44 + f - VALLEY_DROP, z)
    };
    let paint = |x: f32, z: f32| {
        let haze = ((x * 0.16 + z * 0.21).sin() + (x * 0.33 - z * 0.43).cos()) * 0.095;
        rgb(0.115, 0.151, 0.080) * (0.95 + haze)
    };
    for row in -14..37 {
        for col in -19..20 {
            let x = col as f32 * 4.0;
            let z = row as f32 * 4.0;
            let corners = [(x, z), (x, z + 4.0), (x + 4.0, z + 4.0), (x + 4.0, z)];
            for i in [0, 1, 2, 0, 2, 3] {
                let (x, z) = corners[i];
                mesh.vertex(ground(x, z), Vec3::Y, paint(x, z));
            }
        }
    }
    for index in 0..74 {
        let x = rng.range(-49.0, 51.0);
        let z = rng.range(-19.0, 127.0);
        let root = ground(x, z);
        let size = rng.range(0.53, 1.79);
        let phase = rng.range(0.0, TAU);
        for j in 0..5 {
            let a = j as f32 * TAU / 5.0 + phase;
            let direction = Vec3::new(a.cos(), 0.0, a.sin());
            let cross = Vec3::Y.cross(direction);
            let stem = |t: f32| {
                root + direction * size * t + Vec3::Y * size * (0.29 + 0.87 * t - 0.60 * t * t)
            };
            for i in 0..5 {
                let t = (i as f32 + 1.0) / 5.0;
                let at = stem(t);
                let width = (1.0 - t * 0.78) * size * 0.35;
                for side in [-1.0, 1.0] {
                    let tip = at + cross * width * side + direction * width * 0.68;
                    let color = LEAF * rng.range(0.66, 1.36);
                    if index % 3 == 0 {
                        mesh.leaf(at, tip, width * 0.25, color);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::traversal::{Input, Mode, Player};
    use bevy_math::Vec2;

    #[test]
    fn generated_route_geometry_and_collision_are_bounded_and_reproducible() {
        let mut course = Course::boughward();
        let mesh = build(&mut course);
        let counts = (course.solids.len(), course.platforms.len());
        let duplicate = build(&mut course);
        assert_eq!(counts, (course.solids.len(), course.platforms.len()));
        assert!(
            (60_000..800_000).contains(&mesh.len()),
            "{} vertices",
            mesh.len()
        );
        assert_eq!(mesh.len() % 3, 0);
        assert_eq!(mesh.len(), duplicate.len());
        assert!(mesh.iter().zip(duplicate).all(|(a, b)| {
            a.position == b.position
                && a.normal == b.normal
                && a.color == b.color
                && a.material == b.material
                && a.position.into_iter().all(f32::is_finite)
                && a.normal.into_iter().all(f32::is_finite)
                && a.color.into_iter().all(f32::is_finite)
        }));
        assert!(counts.0 >= 35);
        for house in course.houses {
            let open_y = house.center.y + 0.87;
            let leaves_gap = |x: f32| {
                let wall_z = house.center.z
                    + house.half_depth
                        * house.door_side
                        * (1.0 - (x / house.half_width).powi(2)).sqrt();
                let p = Vec3::new(house.center.x + x, open_y, wall_z);
                course
                    .solids
                    .iter()
                    .all(|solid| !p.cmpge(solid.min).all() || !p.cmple(solid.max).all())
            };
            assert!(leaves_gap(0.0));
            assert!(leaves_gap(0.53));
            assert!(leaves_gap(-0.53));
            assert!(!leaves_gap(2.5));
        }
    }

    #[test]
    fn furnished_landing_has_walkable_steps_and_guardrail() {
        let mut course = Course::boughward();
        build(&mut course);
        let next_house = course.houses[1].center;
        let mut player = Player::new(&course);
        player.feet = next_house + Vec3::new(2.3, 0.0, -6.77);
        player.mode = Mode::Walking;
        for _ in 0..240 {
            player.tick(
                &course,
                Input {
                    move_axis: Vec2::X,
                    ..Input::default()
                },
            );
        }
        assert_eq!(player.mode, Mode::Walking);
        assert!(
            (player.feet.y - next_house.y - 0.672).abs() < 0.03,
            "feet at {:?}",
            player.feet
        );
        assert!((next_house.x + 6.1..next_house.x + 6.9).contains(&player.feet.x));
    }
}
