//! The noise and the tube of `portrait/macaw.rs`, without the macaw.

use crate::trace::{Corner, Tri};
use crate::{corner, sheet};
use bevy_math::{Vec3, vec2, vec3};
use std::f32::consts::TAU;

pub use foreplay_fauna::shape::{luck as hash, spots as noise};

pub fn tube(
    tris: &mut Vec<Tri>,
    kind: u16,
    way: &[Vec3],
    size: impl Fn(f32) -> f32,
    around: usize,
    rows: usize,
) {
    let n = way.len() - 1;
    let at = |t: f32| {
        let x = (t * n as f32).clamp(0.0, n as f32 - 0.001);
        let (i, f) = (x as usize, x.fract());
        let get = |k: isize| way[(i as isize + k).clamp(0, n as isize) as usize];
        let [p, q, r, s] = [get(-1), get(0), get(1), get(2)];
        ((q * 2.0)
            + (r - p) * f
            + (p * 2.0 - q * 5.0 + r * 4.0 - s) * f * f
            + (q * 3.0 - p - r * 3.0 + s) * f * f * f)
            * 0.5
    };
    let surf = |u: f32, v: f32| {
        let d = (at((v + 0.01).min(1.0)) - at((v - 0.01).max(0.0))).normalize_or(Vec3::Y);
        let x = d.cross(vec3(0.31, 0.2, 0.93)).normalize();
        let y = d.cross(x);
        at(v) + (x * (u * TAU).cos() + y * (u * TAU).sin()) * size(v)
    };
    let long: f32 = way.windows(2).map(|w| w[0].distance(w[1])).sum();
    sheet(tris, kind, around, rows, |u, v| {
        let mut c = corner(surf(u, v), Vec3::Y, Vec3::ZERO);
        c.n = (c.p - at(v)).normalize_or(Vec3::Y);
        c.uv = vec2(u, v * long);
        c
    });
}
