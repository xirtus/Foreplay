// SPDX-License-Identifier: MPL-2.0
//! Original Oxide held Hunting Blade. The grip follows the skinned right wrist.

use super::{DynColorVertex, Vec3, character::WeaponGrip};

const STEEL: [f32; 3] = [0.35, 0.39, 0.40];
const EDGE: [f32; 3] = [0.57, 0.61, 0.62];
const GUARD: [f32; 3] = [0.20, 0.15, 0.095];
const GRIP: [f32; 3] = [0.11, 0.058, 0.036];

pub(super) fn stage(vertices: &mut Vec<DynColorVertex>, grip: WeaponGrip) {
    let axis = grip.forward;
    let lateral = axis.cross(grip.up).normalize_or(Vec3::X);
    let face = lateral.cross(axis);
    let point = |x: f32, y: f32, z: f32| grip.position + lateral * x + face * y + axis * z;
    let mut tri = |a: Vec3, b: Vec3, c: Vec3, color: [f32; 3], roughness, metal| {
        let normal = (b - a).cross(c - a).normalize_or_zero().to_array();
        for pos in [a, b, c] {
            vertices.push(DynColorVertex {
                pos: pos.to_array(),
                normal,
                uv: [0.0; 2],
                color_rough: [color[0], color[1], color[2], roughness],
                metal_emissive: [metal, 0.0, 0.0, 0.0],
            });
        }
    };
    // Eight-sided elliptical grip with three raised wrap bands and a brass guard.
    let mut grip_ring = |z0, z1, width, depth, color, roughness, metal| {
        for side in 0..8 {
            let theta = side as f32 * std::f32::consts::FRAC_PI_4;
            let next = theta + std::f32::consts::FRAC_PI_4;
            let (s, c) = theta.sin_cos();
            let (ns, nc) = next.sin_cos();
            let a = point(width * c, depth * s, z0);
            let b = point(width * nc, depth * ns, z0);
            let d = point(width * c, depth * s, z1);
            let e = point(width * nc, depth * ns, z1);
            tri(a, d, b, color, roughness, metal);
            tri(b, d, e, color, roughness, metal);
            tri(point(0.0, 0.0, z0), a, b, color, roughness, metal);
            tri(point(0.0, 0.0, z1), e, d, color, roughness, metal);
        }
    };
    grip_ring(-0.070, 0.049, 0.016, 0.012, GRIP, 0.87, 0.0);
    for z in [-0.053, -0.021, 0.011] {
        grip_ring(z, z + 0.005, 0.017, 0.013, GRIP.map(|c| c * 1.33), 0.8, 0.0);
    }
    grip_ring(-0.075, -0.065, 0.017, 0.013, GUARD, 0.45, 0.69);
    grip_ring(0.045, 0.059, 0.039, 0.012, GUARD, 0.39, 0.75);

    // Ring profiles leave a crisp bevel and a slightly hooked clip point.
    let section = |z, width, ridge| {
        [
            point(width, 0.0, z),
            point(width * 0.57, ridge, z),
            point(-width * 0.55, ridge, z),
            point(-width, 0.0, z),
            point(-width * 0.55, -ridge, z),
            point(width * 0.57, -ridge, z),
        ]
    };
    let sections = [
        section(0.052, 0.026, 0.004),
        section(0.160, 0.021, 0.0035),
        section(0.229, 0.012, 0.0025),
    ];
    let tip = point(-0.006, 0.0, 0.278);
    for i in 0..6 {
        let j = (i + 1) % 6;
        let color = if i == 1 || i == 4 { STEEL } else { EDGE };
        for pair in sections.windows(2) {
            tri(pair[0][i], pair[1][i], pair[0][j], color, 0.31, 0.91);
            tri(pair[0][j], pair[1][i], pair[1][j], color, 0.31, 0.91);
        }
        tri(sections[2][i], tip, sections[2][j], color, 0.31, 0.91);
    }
}
