// SPDX-License-Identifier: MPL-2.0
//! Analytic stand-ins for engine builtin primitives. Local UE centimeters,
//! Z-up with a centered pivot, 100 cm across each non-flat extent.
use super::*;
use std::f32::consts::{PI, TAU};
pub(super) fn shape(id: u32) -> Option<Vec<u8>> {
    if !(1_000_001..=1_000_005).contains(&id) {
        return None;
    }
    let mut points = Vec::<[f32; 8]>::new();
    let vertex =
        |p: Vec3, n: Vec3, u: f32, v: f32| [p.x * 50., p.y * 50., p.z * 50., n.x, n.y, n.z, u, v];
    let mut emit = |a, b, c| points.extend([a, b, c]);
    if id <= 1_000_002 {
        for n in [Vec3::Z, -Vec3::Z, Vec3::X, -Vec3::X, Vec3::Y, -Vec3::Y] {
            let axis = if n.z.abs() > 0. {
                Vec3::X
            } else {
                Vec3::Z.cross(n)
            };
            let up = n.cross(axis);
            let center = if id == 1_000_002 { Vec3::ZERO } else { n };
            let at = |u: f32, v: f32| {
                vertex(center + axis * (2. * u - 1.) + up * (1. - 2. * v), n, u, v)
            };
            emit(at(0., 1.), at(1., 1.), at(1., 0.));
            emit(at(0., 1.), at(1., 0.), at(0., 0.));
            if id == 1_000_002 {
                break;
            }
        }
    } else {
        let radial = |u: f32| Vec3::new((u * TAU).cos(), (u * TAU).sin(), 0.);
        for i in 0..32 {
            let left = i as f32 / 32.;
            let right = (i + 1) as f32 / 32.;
            if id == 1_000_003 {
                let at = |u: f32, v: f32| {
                    let a = v * PI;
                    let n = if v == 0. {
                        Vec3::Z
                    } else if v == 1. {
                        -Vec3::Z
                    } else {
                        radial(u) * a.sin() + Vec3::Z * a.cos()
                    };
                    vertex(n, n, u, v)
                };
                for j in 0..16 {
                    let v = j as f32 / 16.;
                    let w = (j + 1) as f32 / 16.;
                    if j != 15 {
                        emit(at(left, w), at(right, w), at(right, v));
                    }
                    if j != 0 {
                        emit(at(left, w), at(right, v), at(left, v));
                    }
                }
            } else {
                let cone = id == 1_000_005;
                let side = |u: f32, z: f32| {
                    let r = radial(u);
                    let p = r * if cone && z > 0. { 0. } else { 1. } + Vec3::Z * z;
                    let n = if cone {
                        (r + Vec3::Z * 0.5).normalize()
                    } else {
                        r
                    };
                    vertex(p, n, u, (1. - z) * 0.5)
                };
                emit(side(left, -1.), side(right, -1.), side(right, 1.));
                if !cone {
                    emit(side(left, -1.), side(right, 1.), side(left, 1.));
                }
                for n in [-Vec3::Z, Vec3::Z] {
                    let cap = |u: f32| {
                        let r = radial(u);
                        vertex(n + r, n, 0.5 + r.x * 0.5, 0.5 - r.y * 0.5)
                    };
                    let pivot = vertex(n, n, 0.5, 0.5);
                    if n.z < 0. {
                        emit(pivot, cap(right), cap(left));
                    } else if !cone {
                        emit(pivot, cap(left), cap(right));
                    }
                }
            }
        }
    }
    let count = points.len() as u32;
    let mut data = b"FPUE5MSH".to_vec();
    for word in [count, count, 1, 0, 0, count] {
        data.extend(word.to_le_bytes());
    }
    for p in points {
        for value in p {
            data.extend(value.to_le_bytes());
        }
    }
    for i in 0..count {
        data.extend(i.to_le_bytes());
    }
    Some(data)
}
