// SPDX-License-Identifier: MPL-2.0
//! Look-at camera helper (column-major, right-handed, wgpu depth 0..1).

use crate::{ScatterCamera, SunShadow};

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn norm(a: [f32; 3]) -> [f32; 3] {
    let l = dot(a, a).sqrt();
    [a[0] / l, a[1] / l, a[2] / l]
}

/// Camera at `eye` looking at `target`, vertical field of view `fovy` radians.
#[must_use]
pub fn look_at(eye: [f32; 3], target: [f32; 3], fovy: f32, width: u32, height: u32, near: f32, far: f32) -> ScatterCamera {
    let f = norm(sub(target, eye));
    let s = norm(cross(f, [0.0, 1.0, 0.0]));
    let u = cross(s, f);
    let view = [
        [s[0], u[0], -f[0], 0.0],
        [s[1], u[1], -f[1], 0.0],
        [s[2], u[2], -f[2], 0.0],
        [-dot(s, eye), -dot(u, eye), dot(f, eye), 1.0],
    ];
    let aspect = width as f32 / height as f32;
    let t = 1.0 / (fovy * 0.5).tan();
    let proj = [
        [t / aspect, 0.0, 0.0, 0.0],
        [0.0, t, 0.0, 0.0],
        [0.0, 0.0, far / (near - far), -1.0],
        [0.0, 0.0, near * far / (near - far), 0.0],
    ];
    let mut vp = [[0.0f32; 4]; 4];
    for c in 0..4 {
        for r in 0..4 {
            vp[c][r] = (0..4).map(|k| proj[k][r] * view[c][k]).sum();
        }
    }
    ScatterCamera { view_proj: vp, position: eye, proj_scale: height as f32 * 0.5 * t }
}

/// The sun's orthographic view for a shadow map `size` pixels wide, snapped to whole texels so
/// shadows do not crawl when `center` moves.
#[must_use]
pub fn sun_ortho(shadow: &SunShadow, sun_dir: [f32; 3], size: u32) -> [[f32; 4]; 4] {
    let f = norm([-sun_dir[0], -sun_dir[1], -sun_dir[2]]);
    let up = if f[1].abs() > 0.95 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    let s = norm(cross(f, up));
    let u = cross(s, f);
    let texel = 2.0 * shadow.radius / size as f32;
    let snap = |x: f32| (x / texel).floor() * texel;
    let (cx, cy, cz) = (snap(dot(s, shadow.center)), snap(dot(u, shadow.center)), dot(f, shadow.center));
    let (k, depth) = (1.0 / shadow.radius, shadow.reach + shadow.radius);
    let near = cz - shadow.reach;
    [
        [s[0] * k, u[0] * k, f[0] / depth, 0.0],
        [s[1] * k, u[1] * k, f[1] / depth, 0.0],
        [s[2] * k, u[2] * k, f[2] / depth, 0.0],
        [-cx * k, -cy * k, -near / depth, 1.0],
    ]
}
