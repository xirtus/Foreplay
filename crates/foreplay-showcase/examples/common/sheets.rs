//! The few helpers which the fur of `foreplay-fauna`'s pictures asks of its host.

use crate::trace::{Corner, Tri};
use bevy_math::{Vec2, Vec3};

pub fn corner(p: Vec3, n: Vec3, colour: Vec3) -> Corner {
    Corner {
        p,
        n,
        colour,
        uv: Vec2::ZERO,
    }
}

/// A sheet of `nu` by `nv` faces.
pub fn sheet(tris: &mut Vec<Tri>, kind: u16, nu: usize, nv: usize, at: impl Fn(f32, f32) -> Corner) {
    let grid: Vec<Corner> = (0..=nv)
        .flat_map(|j| (0..=nu).map(move |i| (i, j)))
        .map(|(i, j)| at(i as f32 / nu as f32, j as f32 / nv as f32))
        .collect();
    for j in 0..nv {
        for i in 0..nu {
            let a = j * (nu + 1) + i;
            let (b, c, d) = (a + 1, a + nu + 1, a + nu + 2);
            for t in [[a, b, c], [b, d, c]] {
                tris.push(Tri {
                    c: t.map(|k| grid[k]),
                    kind,
                });
            }
        }
    }
}

/// Where a surface leans, from its own shape.
pub fn bent(at: impl Fn(f32, f32) -> Vec3, u: f32, v: f32) -> Vec3 {
    let e = 0.004;
    (at(u + e, v) - at(u - e, v))
        .cross(at(u, v + e) - at(u, v - e))
        .normalize_or(Vec3::Y)
}

pub fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}
