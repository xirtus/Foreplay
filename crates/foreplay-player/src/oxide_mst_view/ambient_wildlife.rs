// SPDX-License-Identifier: MPL-2.0
//! View-only shorebirds and shoals around the Timber Camp inlet.

use super::{DynColorVertex, OxideCollisionWorld, water};
use bevy_math::{Quat, Vec3, Vec3Swizzles};
use std::f32::consts::TAU;

const INLET: Vec3 = Vec3::new(0.0, 19.0, 78.0);
const WHITE: [f32; 3] = [0.79, 0.80, 0.77];
const MANTLE: [f32; 3] = [0.43, 0.48, 0.51];
const PRIMARY: [f32; 3] = [0.10, 0.12, 0.15];

pub(super) fn stage(
    out: &mut Vec<DynColorVertex>,
    collider: &OxideCollisionWorld,
    viewer: Vec3,
    time: f32,
) {
    if !time.is_finite() {
        return;
    }
    if (viewer - INLET).xz().length_squared() < 90.0 * 90.0 {
        shorebirds(out, time);
    }
    for (index, center) in [water::FALL_POOL, Vec3::new(-32.0, 0.6, 60.0)]
        .into_iter()
        .enumerate()
    {
        if (viewer - center).length_squared() < 62.0 * 62.0 {
            shoal(out, collider, center, time, index as f32 * 2.8);
        }
    }
}

fn shorebirds(out: &mut Vec<DynColorVertex>, time: f32) {
    for i in 0..4 {
        let member = i as f32;
        let t = time * (0.32 + member * 0.007) + member * 0.18 + 0.66;
        let (s, c) = t.sin_cos();
        let radius = 19.0 + 1.7 * member;
        let pos = INLET + Vec3::new(c * radius, (t * 2.0 + member).sin() * 1.1, s * 14.5);
        let tangent = Vec3::new(-s * radius, 0.0, c * 14.5);
        let yaw = (-tangent.x).atan2(-tangent.z);
        let bank = 0.24 + (t + member * 0.39).cos() * 0.13;
        let transform = |p| pos + (Quat::from_rotation_y(yaw) * Quat::from_rotation_z(bank)) * p;
        let flap = ((t + member * 0.21).sin() * 0.60 + 0.48).clamp(0.04, 1.0);
        let phase = time * 12.1 + member * 0.91;
        gull(out, transform, phase, flap);
    }
}

fn shoal(
    out: &mut Vec<DynColorVertex>,
    collider: &OxideCollisionWorld,
    center: Vec3,
    time: f32,
    phase: f32,
) {
    let (s, c) = (time * 0.18 + phase).sin_cos();
    let school = center + Vec3::new(c * 2.8, 0.0, s * 1.75);
    let heading = Vec3::new(-s * 2.8, 0.0, c * 1.75).normalize_or(Vec3::Z);
    let lateral = heading.cross(Vec3::Y);
    for i in 0..12 {
        let index = i as f32;
        let row = (i / 3) as f32;
        let column = (i % 3) as f32 - 1.0;
        let pulse = (time * 2.7 + index * 1.83).sin();
        let mut pos = school
            - heading * (row * 0.53 + pulse * 0.18)
            + lateral * (column * (0.30 + row * 0.13) + pulse * 0.08);
        let Some(water) = water::locomotion_water(collider, pos) else {
            continue;
        };
        if water.depth < 0.55 {
            continue;
        }
        pos.y = water.surface_height - (0.45 + row * 0.10 + pulse * 0.07).min(water.depth - 0.17);
        let size = 0.80 + (index * 1.117).cos() * 0.20;
        let facing = (heading + lateral * pulse * 0.17).normalize_or(heading);
        let side = facing.cross(Vec3::Y);
        let place = |x, y, z| pos + size * (side * x + Vec3::Y * y + facing * z);
        let nose = place(0.0, 0.0, 0.22);
        let tail = place(pulse * 0.045, 0.0, -0.18);
        let dorsal = place(0.0, 0.067, 0.015);
        let belly = place(0.0, -0.047, 0.025);
        let back = [0.15, 0.25, 0.24];
        let flank = [0.46, 0.52, 0.45];
        for sign in [-1.0, 1.0] {
            let shoulder = place(sign * 0.035, 0.0, 0.055);
            let faces = [
                ([nose, dorsal, shoulder], back),
                ([dorsal, tail, shoulder], back),
                ([nose, shoulder, belly], flank),
                ([shoulder, tail, belly], flank),
            ];
            for (mut face, color) in faces {
                if sign < 0.0 {
                    face.swap(1, 2);
                }
                triangle(out, face[0], face[1], face[2], color);
            }
        }
        let upper = place(pulse * 0.14, 0.075, -0.31);
        let lower = place(pulse * 0.14, -0.064, -0.31);
        triangle(out, tail, upper, lower, back);
        triangle(out, tail, lower, upper, back);
    }
}

fn gull(out: &mut Vec<DynColorVertex>, transform: impl Fn(Vec3) -> Vec3, phase: f32, flap: f32) {
    let mut face = |points: [Vec3; 3], color| {
        let [a, b, c] = points.map(&transform);
        triangle(out, a, b, c, color);
        triangle(out, a, c, b, color);
    };
    let nose = Vec3::new(0.0, 0.03, -0.28);
    let rump = Vec3::new(0.0, 0.006, 0.21);
    for i in 0..8 {
        let ring = |j| {
            let (s, c) = (TAU * j as f32 / 8.0).sin_cos();
            Vec3::new(s * 0.073, c * 0.071, -0.07)
        };
        let (a, b) = (ring(i), ring(i + 1));
        face([nose, a, b], WHITE);
        face([rump, b, a], WHITE);
    }
    face(
        [
            nose,
            Vec3::new(0.0, 0.016, -0.36),
            Vec3::new(0.021, 0.012, -0.25),
        ],
        [0.78, 0.53, 0.13],
    );
    face(
        [
            nose,
            Vec3::new(0.0, 0.016, -0.36),
            Vec3::new(-0.021, 0.012, -0.25),
        ],
        [0.78, 0.53, 0.13],
    );
    face(
        [
            rump - Vec3::X * 0.034,
            Vec3::new(-0.096, -0.01, 0.32),
            Vec3::new(0.096, -0.01, 0.32),
        ],
        WHITE,
    );
    face(
        [
            rump - Vec3::X * 0.034,
            Vec3::new(0.096, -0.01, 0.32),
            rump + Vec3::X * 0.034,
        ],
        WHITE,
    );

    // Mirrors the two-joint wing cadence in FernbankWorldPropsPass::push_seagull.
    let inner_flap = phase.sin() * 0.46 * flap;
    let outer_flap = (phase - 0.55).sin() * 0.36 * flap;
    for side in [-1.0, 1.0] {
        let root = Vec3::new(side * 0.060, 0.022, -0.10);
        let inner = Quat::from_rotation_z(side * inner_flap);
        let elbow = root + inner * Vec3::new(side * 0.31, 0.025, 0.042);
        let outer = inner * Quat::from_rotation_z(side * outer_flap);
        let wrist = elbow + outer * Vec3::new(side * 0.21, 0.005, 0.012);
        let inner_trail = root + inner * Vec3::new(side * 0.08, -0.016, 0.20);
        let outer_trail = elbow + outer * Vec3::new(side * 0.085, -0.009, 0.163);
        let crest = elbow + inner * Vec3::new(-side * 0.109, 0.031, 0.062);
        face([root, elbow, crest], MANTLE);
        face([root, crest, inner_trail], MANTLE);
        face([crest, elbow, outer_trail], WHITE);
        face([crest, outer_trail, inner_trail], WHITE);
        face([elbow, wrist, outer_trail], MANTLE);
        for feather in 0..4 {
            let t = feather as f32 / 4.0;
            let next = t + 0.25;
            let start = wrist.lerp(outer_trail, t);
            let end = wrist.lerp(outer_trail, next);
            let tip =
                wrist + outer * Vec3::new(side * (0.16 - t * 0.102), -t * 0.012, 0.055 + t * 0.112);
            face([start, tip, end], PRIMARY);
        }
    }
}

fn triangle(out: &mut Vec<DynColorVertex>, a: Vec3, b: Vec3, c: Vec3, color: [f32; 3]) {
    let normal = (b - a).cross(c - a).normalize_or(Vec3::Y).to_array();
    out.extend([a, b, c].map(|p| DynColorVertex {
        pos: p.to_array(),
        normal,
        uv: [0.5; 2],
        color_rough: [color[0], color[1], color[2], 0.76],
        metal_emissive: [0.0, 0.0, 0.0, 1.0],
    }));
}
