// SPDX-License-Identifier: MPL-2.0
//! The mounted aircraft and 4x4 have solid material groups and no texture
//! maps. Use their spare UVs for a finish index and baked accessibility.
//! All measurements below are in baked GLB coordinates, before actor scale.

use super::{Mat4, Point, Vec3};
use std::f32::consts::TAU;

pub(super) fn finish(name: &str) -> f32 {
    match name {
        "Graphite" => 1.,          // blades
        "Ivory enamel" => 2.,      // airframe
        "Deep ocean enamel" => 3., // nacelles, fin, side trim
        "Satin aluminium" => 4.,
        "Tinted glazing" | "Glass_Wet" | "Glass_Dark" => 5.,
        "Tread rubber" | "Rubber_Tire" => 6.,
        "Canvas_Top" => 7.,
        "Chrome_Trim" | "Brass_Trim" => 8.,
        "Paint_Olive" | "Paint_Olive_Dark" | "Paint_Ochre_Trim" | "Paint_Cream" => 9.,
        "Taillight_Glow" => 10.,
        "Headlight_Glow" | "Needle_Glow" => 11.,
        "Leather_Seat" => 12.,
        "Amber_Lamp" => 13.,
        "Paint_Oxblood" => 14.,
        "Paint_Taxi_Faded" => 15.,
        _ => 0.,
    }
}

// Both rotors are merged into one material node. Spinner caps share
// another mesh with wing spars and wheel hubs, well aft of the prop disc.
pub(super) fn prop_joint(part: f32, p: Vec3) -> u16 {
    if part == 1. || (part == 4. && p.z > 3. && p.x.abs() > 2.0) {
        1 + u16::from(p.x > 0.)
    } else {
        0
    }
}

pub(super) fn props(time: f32, z: f32) -> [Mat4; 2] {
    // Derive phase from simulation time and distance down-course. This is
    // deterministic on seeking and pausing. No render-rate accumulator.
    let turns = time * 9.35 - z * 0.167;
    [-1., 1.].map(|side| {
        let center = Vec3::new(side * 2.65, 2.05, 3.40);
        let angle = side * TAU * turns.fract();
        Mat4::from_translation(center)
            * Mat4::from_rotation_z(angle)
            * Mat4::from_translation(-center)
    })
}

// Bake broad cabin and wheel-arch occlusion once per load. A conservative
// surface occupancy field can be discarded after vertex colors are ready.
pub(super) fn occlusion(vertices: &mut [Point], indices: &[u32], min: Vec3, max: Vec3) {
    const N: usize = 72;
    let scale = (N - 2) as f32 / (max - min).max_element();
    let cell = |p: Vec3| (p - min) * scale + Vec3::ONE;
    let index = |p: Vec3| {
        if p.min_element() < 0. || p.max_element() >= N as f32 {
            return None;
        }
        Some((p.z as usize * N + p.y as usize) * N + p.x as usize)
    };
    let mut filled = vec![false; N * N * N];
    for f in indices.chunks_exact(3) {
        if vertices[f[0] as usize].uv[0] == 5. {
            continue;
        } // glass passes light
        let [a, b, c] = [f[0], f[1], f[2]].map(|i| cell(vertices[i as usize].position.into()));
        let slices = (a.distance(b).max(a.distance(c)).ceil() as usize).max(1);
        for i in 0..=slices {
            let t = i as f32 / slices as f32;
            let from = b.lerp(a, t);
            let to = c.lerp(a, t);
            let steps = from.distance(to).ceil() as usize;
            for j in 0..=steps {
                if let Some(k) = index(from.lerp(to, j as f32 / steps.max(1) as f32)) {
                    filled[k] = true;
                }
            }
        }
    }
    // Fibonacci directions over the sphere, weighted by the outward normal.
    let rays: [Vec3; 24] = std::array::from_fn(|i| {
        let y = (i as f32 + 0.5) / 12. - 1.;
        let radius = (1. - y * y).sqrt();
        let (s, c) = (2.3999631 * i as f32).sin_cos();
        Vec3::new(c * radius, y, s * radius)
    });
    for v in vertices {
        let n = Vec3::from_array(v.normal);
        let p = cell(v.position.into()) + n * 0.90;
        let (mut blocked, mut total) = (0., 0.);
        for dir in &rays {
            let w = n.dot(*dir);
            if w <= 0. {
                continue;
            }
            total += w;
            for i in 1..=12 {
                let Some(k) = index(p + *dir * i as f32) else {
                    break;
                };
                if filled[k] {
                    blocked += w * (1. - 0.05 * i as f32);
                    break;
                }
            }
        }
        v.uv[1] = (1. - blocked / total.max(0.001)).clamp(0.13, 1.);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn independently_animated_axles_do_not_orbit_the_plane() {
        let p = props(0.63, -42.);
        assert_eq!(p, props(0.63, -42.));
        assert_ne!(p, props(0.65, -42.));
        assert_ne!(p, props(0.63, -43.));
        for (i, x) in [-2.65, 2.65].into_iter().enumerate() {
            let hub = Vec3::new(x, 2.05, 3.4);
            assert_eq!(prop_joint(4., hub), i as u16 + 1);
            assert_eq!(prop_joint(3., hub), 0);
            assert!(p[i].transform_point3(hub).distance(hub) < 1e-5);
            let tip = p[i].transform_point3(hub + Vec3::Y * 1.2);
            assert!((tip.distance(hub) - 1.2).abs() < 1e-5);
            assert_eq!(tip.z, hub.z);
        }
    }

    #[test]
    #[ignore = "requires the mounted Alpine twinprop and Caiman GLBs"]
    fn mounted_models_keep_bodies_rigid_and_wheels_and_blades_separate() {
        use super::super::{Item, Shape, Source, mount_root};
        let plane = Source::load(Shape::Glider, &mount_root().join("alpine-aircraft.glb")).unwrap();
        assert!(plane.alpine);
        let item = Item::new(
            Shape::Glider,
            Vec3::Y * 0.75,
            Vec3::new(7., 1.5, 5.),
            0xffffff,
        );
        let a = plane.pose(&item, 1., 1.).unwrap();
        let b = plane.pose(&item, 1.02, 1.).unwrap();
        assert_eq!(a.bones[0], b.bones[0]);
        let mut blades = [0; 3];
        let mut caps = [0; 3];
        let model = Mat4::from_cols_array_2d(&a.model);
        let mut min_y = f32::INFINITY;
        for v in &plane.vertices {
            let joint = v.joint[0] as usize;
            if v.uv[0] == 1. {
                blades[joint] += 1;
            }
            if joint > 0 && v.uv[0] == 4. {
                caps[joint] += 1;
            }
            let p = Vec3::from_array(v.position);
            let world = model * Mat4::from_cols_array_2d(&a.bones[joint]);
            let q = world.transform_point3(p);
            min_y = min_y.min(q.y);
            assert!(q.is_finite());
            if joint != 0 {
                assert!(p.z > 3.0 && (v.uv[0] == 1. || v.uv[0] == 4.));
                assert_ne!(a.bones[joint], b.bones[joint]);
            }
        }
        assert_eq!(blades, [0, 18, 18]);
        assert_eq!(caps, [0, 559, 559]);
        assert!(min_y.abs() < 0.0001);
        let car = Source::load(Shape::Car, &mount_root().join("caiman.glb")).unwrap();
        assert!(car.vehicle.is_some());
        let ao = car.vertices.iter().map(|v| v.uv[1]);
        assert!(ao.clone().all(|x| (0.13..=1.).contains(&x)));
        assert!(ao.clone().any(|x| x < 0.4) && ao.clone().any(|x| x > 0.95));
    }
}

// Condor_Body is a parked prop with a twisted, raised hood and a tilted
// roof lamp. Locate those beveled panels in their rest frames (dimensions
// from build_condor_sedan), then reseat them for the moving taxi variant.
// World +Y is up and the front of the car faces -Z.
pub(super) fn roadworthy(finish: f32, mut p: Vec3, mut n: Vec3) -> (Vec3, Vec3) {
    use bevy_math::{Quat, vec3};
    if finish == 14. {
        let center = vec3(0.01, 0.99, -1.46);
        let twist = Quat::from_rotation_z(-2.2f32.to_radians())
            * Quat::from_rotation_x(-7.5f32.to_radians());
        let local = twist.inverse() * (p - center);
        if local.abs().cmple(vec3(0.631, 0.028, 0.621)).all() {
            let tilt = Quat::from_rotation_x(-0.064);
            p = tilt * local + vec3(0., 0.935, -1.46);
            n = tilt * twist.inverse() * n;
        }
    } else if finish == 15. && p.y > 1.46 && p.x.abs() < 0.23 && (p.z + 0.18).abs() < 0.1 {
        let center = vec3(0.02, 1.54, -0.18);
        let unroll = (Quat::from_rotation_y(0.12)
            * Quat::from_rotation_z(0.08)
            * Quat::from_rotation_x(0.04))
        .inverse();
        p = unroll * (p - center) + vec3(0., 1.548, -0.18);
        n = unroll * n;
    } else if finish == 5. && p.x.abs() < 0.72 {
        // Keep the windshield above the underlying metal cabin shell.
        p.z += p.z.signum() * 0.077;
    } else if (finish == 0. || finish == 8.)
        && p.x.abs() < 0.33
        && (-1.96..-1.15).contains(&p.z)
        && p.y > 0.855
    {
        // Recess the exposed air cleaner below the closed hood.
        p.y -= 0.085;
    }
    (p, n)
}
