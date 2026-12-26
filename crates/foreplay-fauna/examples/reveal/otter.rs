//! The whiskers of `portrait/otter.rs`, without the otter.

use crate::trace::Tri;
use crate::{corner, sheet};
use bevy_math::Vec3;
use std::f32::consts::TAU;

pub const WHISKER: u16 = 6;

pub fn bristle(tris: &mut Vec<Tri>, [a, b, c]: [Vec3; 3], thick: f32, colour: Vec3) {
    sheet(tris, WHISKER, 6, 22, |u, v| {
        let p = a.lerp(b, v).lerp(b.lerp(c, v), v);
        let way = (b - a).lerp(c - b, v).normalize_or(Vec3::Y);
        let side = way.any_orthonormal_vector();
        let (s, k) = (u * TAU).sin_cos();
        let n = side * k + way.cross(side) * s;
        corner(
            p + n * thick * (1.0 - 0.88 * v),
            n,
            colour * (0.72 + 0.28 * v),
        )
    });
}
