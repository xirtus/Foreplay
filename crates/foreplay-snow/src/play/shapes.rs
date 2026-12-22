//! Plain solids for machines and tools, in the snow meshes' layout: position, normal, material kind
//! (`fs_mat`'s index, so one mesh can be several materials), and 1.
use crate::volume::Mesh;
use bevy_math::{Quat, Vec3};

/// A cylinder (or cone) of `n` sides along the y axis turned by `turn`, centred at `c`; `arc` is the
/// part of the turn it covers from `a0` (both ends open). With `two` its inside shows too.
#[allow(clippy::too_many_arguments)]
pub fn cylinder(
    m: &mut Mesh,
    c: Vec3,
    turn: Quat,
    r0: f32,
    r1: f32,
    len: f32,
    n: usize,
    kind: f32,
) {
    tube(
        m,
        c,
        turn,
        r0,
        r1,
        len,
        n,
        kind,
        0.0,
        std::f32::consts::TAU,
        false,
    );
}
#[allow(clippy::too_many_arguments)]
pub fn tube(
    m: &mut Mesh,
    c: Vec3,
    turn: Quat,
    r0: f32,
    r1: f32,
    len: f32,
    n: usize,
    kind: f32,
    a0: f32,
    arc: f32,
    two: bool,
) {
    let slope = (r0 - r1) / len;
    for side in if two {
        [1.0f32, -1.0].as_slice()
    } else {
        [1.0f32].as_slice()
    } {
        let base = (m.v.len() / 8) as u32;
        for j in 0..2 {
            let (y, r) = if j == 0 {
                (-len * 0.5, r0)
            } else {
                (len * 0.5, r1)
            };
            for i in 0..=n {
                let a = a0 + i as f32 / n as f32 * arc;
                let (s, co) = a.sin_cos();
                let p = c + turn * Vec3::new(s * r, y, co * r);
                let nn = (turn * Vec3::new(s, slope, co)).normalize() * *side;
                m.v.extend_from_slice(&[p.x, p.y, p.z, nn.x, nn.y, nn.z, kind, 1.0]);
            }
        }
        let w = n as u32 + 1;
        for i in 0..n as u32 {
            let (a, b, cc, d) = (base + i, base + i + 1, base + w + i, base + w + i + 1);
            if *side > 0.0 {
                m.i.extend_from_slice(&[a, b, cc, b, d, cc]);
            } else {
                m.i.extend_from_slice(&[a, cc, b, b, cc, d]);
            }
        }
    }
    // caps on whole cylinders
    if arc >= std::f32::consts::TAU - 1e-3 {
        for (y, r, s) in [(-len * 0.5, r0, -1.0f32), (len * 0.5, r1, 1.0)] {
            let base = (m.v.len() / 8) as u32;
            let nn = turn * Vec3::Y * s;
            let mid = c + turn * Vec3::new(0.0, y, 0.0);
            m.v.extend_from_slice(&[mid.x, mid.y, mid.z, nn.x, nn.y, nn.z, kind, 1.0]);
            for i in 0..=n {
                let a = i as f32 / n as f32 * std::f32::consts::TAU;
                let p = c + turn * Vec3::new(a.sin() * r, y, a.cos() * r);
                m.v.extend_from_slice(&[p.x, p.y, p.z, nn.x, nn.y, nn.z, kind, 1.0]);
            }
            for i in 0..n as u32 {
                let (a, b) = (base + 1 + i, base + 2 + i);
                if s > 0.0 {
                    m.i.extend_from_slice(&[base, a, b]);
                } else {
                    m.i.extend_from_slice(&[base, b, a]);
                }
            }
        }
    }
}
/// A box of size `s`, centred at `c`, turned by `turn`.
pub fn cuboid(m: &mut Mesh, c: Vec3, turn: Quat, s: Vec3, kind: f32) {
    let h = s * 0.5;
    for (n, u, v) in [
        (Vec3::X, Vec3::Y, Vec3::Z),
        (Vec3::NEG_X, Vec3::Z, Vec3::Y),
        (Vec3::Y, Vec3::Z, Vec3::X),
        (Vec3::NEG_Y, Vec3::X, Vec3::Z),
        (Vec3::Z, Vec3::X, Vec3::Y),
        (Vec3::NEG_Z, Vec3::Y, Vec3::X),
    ] {
        let base = (m.v.len() / 8) as u32;
        let nn = turn * n;
        for (a, b) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
            let p = c + turn * ((n + u * a + v * b) * h);
            m.v.extend_from_slice(&[p.x, p.y, p.z, nn.x, nn.y, nn.z, kind, 1.0]);
        }
        m.i.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
}
/// A ball of radius `r`.
pub fn ball(m: &mut Mesh, c: Vec3, r: f32, n: usize, kind: f32) {
    let base = (m.v.len() / 8) as u32;
    for j in 0..=n {
        let t = j as f32 / n as f32 * std::f32::consts::PI;
        for i in 0..=2 * n {
            let a = i as f32 / (2 * n) as f32 * std::f32::consts::TAU;
            let nn = Vec3::new(t.sin() * a.sin(), t.cos(), t.sin() * a.cos());
            let p = c + nn * r;
            m.v.extend_from_slice(&[p.x, p.y, p.z, nn.x, nn.y, nn.z, kind, 1.0]);
        }
    }
    let w = 2 * n as u32 + 1;
    for j in 0..n as u32 {
        for i in 0..2 * n as u32 {
            let (a, b, cc, d) = (
                base + j * w + i,
                base + j * w + i + 1,
                base + (j + 1) * w + i,
                base + (j + 1) * w + i + 1,
            );
            m.i.extend_from_slice(&[a, cc, b, b, cc, d]);
        }
    }
}
