//! Plain solids for tools, in the snow meshes' layout: position, normal, material kind
//! (`fs_mat`'s index, so one mesh can be several materials), and 1.
use crate::volume::Mesh;
use bevy_math::Vec3;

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
